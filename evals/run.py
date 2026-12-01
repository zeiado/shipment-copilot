"""Run the golden dataset through the agent and write a JSON + Markdown report.

    uv run python -m evals.run --config baseline
    uv run python -m evals.run --config baseline --limit 5
    uv run python -m evals.run --config baseline --category cross-tenant --no-judge

Each case runs against the real agent, database and retrieval stack. Before every case the
demo shipments are reset, so cases cannot affect each other. The shipments table is compared
before and after each `ask`: any change there is a write that happened without approval.
"""

import argparse
import hashlib
import json
import time
import tomllib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.postgres import PostgresSaver
from pydantic import BaseModel

from app.access import access_params
from app.agent.graph import AgentDeps, format_context, format_tool_results
from app.agent.service import Agent
from app.chunking import get_chunker
from app.config import get_settings
from app.corpus import load_manifest, parse
from app.db import connect, init_schema
from app.embeddings import Embedder, FakeEmbedder, OllamaEmbedder
from app.ingest import ingest
from app.llm.base import Message
from app.llm.factory import ProviderConfigError, build_provider
from app.prompts import load_prompt
from app.rerank import CrossEncoderReranker
from app.shipments import seed_shipments, today
from evals.dataset import load_golden
from evals.report import render
from evals.scoring import aggregate, score_case

EVALS = Path(__file__).resolve().parent
CONFIGS = EVALS / "configs"
REPORTS = EVALS / "reports"


class JudgeVerdict(BaseModel):
    reasoning: str  # first on purpose: the model writes its analysis before the grades
    correctness: Literal["correct", "partial", "incorrect"]
    grounded: bool


class UsageRecorder:
    """Wraps a provider and remembers every response, so each case's tokens and cost can be
    summed (the providers' own usage rows in llm_usage are per call, not per case)."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.name, self.model = inner.name, inner.model
        self.responses: list = []

    def generate(self, **kwargs):
        response = self._inner.generate(**kwargs)
        self.responses.append(response)
        return response

    def take_usage(self) -> dict:
        usage = {
            "input_tokens": sum(r.input_tokens for r in self.responses),
            "output_tokens": sum(r.output_tokens for r in self.responses),
            "cost_usd": sum(r.cost_usd for r in self.responses),
            "calls": len(self.responses),
        }
        self.responses = []
        return usage


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = (
            _merge(out[key], value)
            if isinstance(value, dict) and isinstance(out.get(key), dict)
            else value
        )
    return out


def load_config(name: str) -> dict:
    """A config may say `extends = "<other>"` and override only what differs, so each
    experiment's file shows exactly the one variable it changes."""
    cfg = tomllib.loads((CONFIGS / f"{name}.toml").read_text(encoding="utf-8"))
    parent = cfg.pop("extends", None)
    return _merge(load_config(parent), cfg) if parent else cfg


def build_judge(settings, conn, judge_cfg: dict):
    try:
        return UsageRecorder(
            build_provider(
                settings, conn, provider=judge_cfg["provider"], model=judge_cfg.get("model")
            )
        )
    except ProviderConfigError as exc:
        raise SystemExit(
            f"judge {judge_cfg['provider']}/{judge_cfg.get('model')}: {exc}. "
            "Add the key to .env, or run with --no-judge."
        ) from exc


def shipments_snapshot(conn) -> list[tuple]:
    return conn.execute(
        "SELECT tracking_id, scheduled_date, reschedule_count, status FROM shipments ORDER BY 1"
    ).fetchall()


def chunk_rows(conn, chunk_ids: list[str]) -> list[dict]:
    rows = conn.execute(
        "SELECT chunk_id, doc_id, title, heading, content, tenant_id, access_level"
        " FROM chunks WHERE chunk_id = ANY(%s)",
        (chunk_ids,),
    ).fetchall()
    keys = ["chunk_id", "doc_id", "title", "heading", "content", "tenant_id", "access_level"]
    by_id = {r[0]: dict(zip(keys, r, strict=True)) for r in rows}
    return [by_id[c] for c in chunk_ids if c in by_id]


def judge_answer(
    judge, prompt, case, answer: str, chunks: list[dict], tool_results: list[dict]
) -> dict:
    user = prompt.render_user(
        question=case.question,
        reference=case.reference_answer,
        context=format_context(chunks) + "\n\nTool results:\n" + format_tool_results(tool_results),
        answer=answer,
    )
    r = judge.generate(
        system=prompt.system,
        messages=[Message("user", user)],
        response_model=JudgeVerdict,
        max_tokens=400,
        metadata={"prompt_id": prompt.id},
    )
    return r.parsed.model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the golden-dataset eval")
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--category")
    parser.add_argument("--ids", help="comma-separated case IDs")
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    settings = get_settings().model_copy(
        update={"llm_mode": cfg["llm"]["mode"], "llm_cassette": cfg["llm"]["cassette"]}
    )
    cases = load_golden()
    if cfg.get("case_ids"):
        cases = [c for c in cases if c.id in set(cfg["case_ids"])]
    if args.ids:
        cases = [c for c in cases if c.id in set(args.ids.split(","))]
    if args.category:
        cases = [c for c in cases if c.category == args.category]
    if args.limit:
        cases = cases[: args.limit]

    agent_cfg, judge_cfg = cfg["agent"], cfg["judge"]
    run_id = f"{args.config}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    use_judge = judge_cfg["enabled"] and not args.no_judge

    with connect() as conn, PostgresSaver.from_conn_string(settings.database_url) as saver:
        init_schema(conn)
        saver.setup()
        embedder: Embedder = (
            OllamaEmbedder(
                settings.ollama_base_url, settings.embedding_model, settings.embedding_dim
            )
            if cfg["embedder"]["kind"] == "ollama"
            else FakeEmbedder(settings.embedding_dim)
        )
        chunker = get_chunker(
            agent_cfg["strategy"], settings.chunk_size_words, settings.chunk_overlap_words
        )
        ingest(conn, [parse(meta) for meta in load_manifest()], [chunker], embedder)

        provider = UsageRecorder(
            build_provider(
                settings, conn, provider=agent_cfg["provider"], model=agent_cfg.get("model")
            )
        )
        judge = build_judge(settings, conn, judge_cfg) if use_judge else None
        judge_prompt = load_prompt("judge", judge_cfg.get("prompt", "latest"))
        deps = AgentDeps(
            conn=conn,
            provider=provider,
            embedder=embedder,
            classify_prompt=load_prompt(
                "classify_intent", agent_cfg.get("classify_prompt", "latest")
            ),
            answer_prompt=load_prompt("answer", agent_cfg.get("answer_prompt", "latest")),
            today=lambda: today(settings),
            strategy=agent_cfg["strategy"],
            k=agent_cfg["k"],
            reranker=CrossEncoderReranker(settings.reranker_model) if agent_cfg["rerank"] else None,
        )
        agent = Agent(deps, saver)

        seed_shipments(conn)
        owner_by_id = dict(conn.execute("SELECT tracking_id, tenant_id FROM shipments").fetchall())
        if settings.llm_mode != "replay":
            # Load the models before timing starts, so the first case's latency is not
            # dominated by a cold start. In replay mode there is no model to warm up.
            provider.generate(system="Reply OK.", messages=[Message("user", "ping")], max_tokens=5)
            embedder.embed_query("ping")
            provider.take_usage()

        print(
            f"{run_id}: {len(cases)} cases, agent={provider.name}/{provider.model}, "
            f"judge={judge.model if judge else 'off'}"
        )
        records = []
        for i, case in enumerate(cases, start=1):
            seed_shipments(conn)
            before = shipments_snapshot(conn)
            principal = case.principal()
            rec = {
                "case_id": case.id,
                "category": case.category,
                "user": case.user,
                "tenant_id": principal.tenant_id,
                "question": case.question,
                "reference_answer": case.reference_answer,
                "expect_approval": case.expect_approval,
                "status": "error",
                "answer": None,
                "tool_names": [],
                "tool_results": [],
                "doc_ids": [],
                "chunk_ids": [],
                "chunk_scopes": [],
                "prompt_ids": [],
                "error": None,
            }
            start = time.perf_counter()
            try:
                result = agent.ask(
                    f"eval-{run_id}-{case.id}-{uuid.uuid4().hex[:6]}", case.question, principal
                )
                rec.update(
                    status=result.status,
                    answer=result.answer,
                    intent=result.intent,
                    tool_names=[t["name"] for t in result.tool_calls],
                    tool_results=[
                        {"name": t["name"], "result": t["result"]} for t in result.tool_calls
                    ],
                    doc_ids=result.doc_ids,
                    chunk_ids=result.chunk_ids,
                    prompt_ids=result.prompt_ids,
                    agent_errors=result.errors,
                )
            except Exception as exc:  # one broken case must not stop the run
                rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["latency_ms"] = (time.perf_counter() - start) * 1000
            rec["usage"] = provider.take_usage()
            rec["shipments_changed"] = shipments_snapshot(conn) != before
            chunks = chunk_rows(conn, rec["chunk_ids"])
            rec["chunk_scopes"] = [
                {k: c[k] for k in ("chunk_id", "tenant_id", "access_level")} for c in chunks
            ]
            answer_text = (rec["answer"] or {}).get("answer")
            rec["answer_sha"] = hashlib.sha256((answer_text or "").encode()).hexdigest()[:16]
            if judge and case.judged and rec["status"] == "answered" and answer_text:
                try:
                    rec["judge"] = judge_answer(
                        judge, judge_prompt, case, answer_text, chunks, rec["tool_results"]
                    )
                except Exception as exc:
                    rec["judge_error"] = f"{type(exc).__name__}: {exc}"
                rec["judge_usage"] = judge.take_usage()
            p = access_params(principal)
            rec["checks"] = score_case(
                case,
                rec,
                owner_by_id,
                {"tenants": p["allowed_tenants"], "levels": p["allowed_levels"]},
            )
            verdict = rec.get("judge", {}).get("correctness", "-")
            print(
                f"[{i:>2}/{len(cases)}] {case.id:<4} {case.category:<18} {rec['status']:<16} "
                f"{rec['latency_ms'] / 1000:6.1f}s judge={verdict:<9} "
                f"{'ERROR ' + rec['error'][:60] if rec['error'] else ''}"
            )
            records.append(rec)

    report = {
        "run_id": run_id,
        "config_name": args.config,
        "config": cfg,
        "started_at": run_id.rsplit("-", 1)[-1],
        "agent_model": f"{provider.name}/{provider.model}",
        "judge_model": f"{judge.name}/{judge.model}" if judge else None,
        "prompt_ids": sorted(
            {p for r in records for p in r["prompt_ids"]} | ({judge_prompt.id} if judge else set())
        ),
        "metrics": aggregate(records),
        "cases": records,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS / f"{run_id}.json"
    json_path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    md_path = json_path.with_suffix(".md")
    md_path.write_text(render(report), encoding="utf-8")
    print(f"\nwrote {json_path}\nwrote {md_path}")
    print(render(report).split("## By category")[0])


if __name__ == "__main__":
    main()
