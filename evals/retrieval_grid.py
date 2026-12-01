"""Retrieval-only experiment: chunking strategy x reranker, no LLM involved.

    uv run python -m evals.retrieval_grid            # 2 strategies x rerank on/off, k=5

The agent retrieves with the user's question verbatim, so running `retrieve()` on each golden
question reproduces exactly what the agent would see, without the minutes per case and the
noise an LLM adds. Every question runs as its own user, so the leak check covers all 50
cases in every configuration.

Latency is search (+ rerank) only: each question is embedded once and the vector is reused,
because the embedding cost is the same in every configuration.
"""

import argparse
import json
import time
from datetime import UTC, datetime

from app.access import access_params
from app.chunking import get_chunker
from app.config import get_settings
from app.corpus import load_manifest, parse
from app.db import connect, init_schema
from app.embeddings import OllamaEmbedder
from app.ingest import ingest
from app.rerank import CrossEncoderReranker
from app.retrieval import retrieve
from evals import metrics as m
from evals.dataset import load_golden
from evals.run import REPORTS, chunk_rows

GRID = [("fixed", False), ("fixed", True), ("heading", False), ("heading", True)]


class CachedEmbedder:
    """Embeds each query once; the grid asks the same 50 questions four times."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}

    def embed_query(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = self._inner.embed_query(text)
        return self._cache[text]


def hit_at(doc_ids: list[str], expected: list[str], n: int) -> bool:
    """Hit within the first n distinct documents."""
    return bool(set(m.ranked_docs(doc_ids)[:n]) & set(expected))


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["expected"]]
    by_cat: dict[str, list[dict]] = {}
    for r in scored:
        by_cat.setdefault(r["category"], []).append(r)
    lat = [r["latency_ms"] for r in rows]
    return {
        "n": len(scored),
        "hit@1": m.rate(hit_at(r["doc_ids"], r["expected"], 1) for r in scored),
        "hit@3": m.rate(hit_at(r["doc_ids"], r["expected"], 3) for r in scored),
        "hit@5": m.rate(m.hit(r["doc_ids"], r["expected"]) for r in scored),
        "mrr": m.mean(m.reciprocal_rank(r["doc_ids"], r["expected"]) for r in scored),
        "recall@5": m.mean(m.recall(r["doc_ids"], r["expected"]) for r in scored),
        "latency_p50_ms": m.percentile(lat, 50),
        "latency_p95_ms": m.percentile(lat, 95),
        "leaks": sum(len(r["leaks"]) for r in rows),
        "hit@5_by_category": {
            cat: m.rate(m.hit(r["doc_ids"], r["expected"]) for r in rs)
            for cat, rs in sorted(by_cat.items())
        },
    }


def render(result: dict) -> str:
    names = list(result["configs"])
    s = result["configs"]
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    lines = [
        f"# Retrieval grid `{result['run_id']}`",
        "",
        f"k={result['k']}, rerank candidates={result['candidates']}, "
        f"embedder={result['embedder']}, reranker={result['reranker']}. "
        f"Retrieval metrics over the {s[names[0]]['summary']['n']} cases with expected "
        f"documents; leaks over all {result['cases']} cases.",
        "",
        "| Config | Hit@1 | Hit@3 | Hit@5 | MRR | Recall@5 | p50 | p95 | Leaks |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        x = s[name]["summary"]
        lines.append(
            f"| {name} | {pct(x['hit@1'])} | {pct(x['hit@3'])} | {pct(x['hit@5'])} "
            f"| {x['mrr']:.2f} | {pct(x['recall@5'])} | {x['latency_p50_ms']:.0f} ms "
            f"| {x['latency_p95_ms']:.0f} ms | {x['leaks']} |"
        )
    cats = list(s[names[0]]["summary"]["hit@5_by_category"])
    lines += ["", "## Hit@5 by category", "", "| Category | " + " | ".join(names) + " |"]
    lines.append("|---" * (len(names) + 1) + "|")
    for cat in cats:
        cells = [pct(s[n]["summary"]["hit@5_by_category"][cat]) for n in names]
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += ["", "## Cases that miss in at least one config", ""]
    lines += ["| Case | Question | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    for case_id, row in result["misses"].items():
        cells = ["hit" if row[n] else "**miss**" for n in names]
        lines.append(f"| {case_id} | {row['question'][:60]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunking x reranker retrieval experiment")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=20)
    args = parser.parse_args()

    settings = get_settings()
    cases = load_golden()
    embedder = CachedEmbedder(
        OllamaEmbedder(settings.ollama_base_url, settings.embedding_model, settings.embedding_dim)
    )
    reranker = CrossEncoderReranker(settings.reranker_model)
    run_id = f"retrieval-grid-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    configs: dict[str, dict] = {}

    with connect() as conn:
        init_schema(conn)
        chunkers = [
            get_chunker(s, settings.chunk_size_words, settings.chunk_overlap_words)
            for s in ("fixed", "heading")
        ]
        ingest(conn, [parse(meta) for meta in load_manifest()], chunkers, embedder._inner)
        for c in cases:  # embed every question once, before any timing
            embedder.embed_query(c.question)
        reranker.score("warm-up", ["load the model before timing"])

        for strategy, use_rerank in GRID:
            name = f"{strategy}{' + rerank' if use_rerank else ''}"
            rows = []
            for c in cases:
                principal = c.principal()
                start = time.perf_counter()
                found = retrieve(
                    conn,
                    c.question,
                    principal,
                    embedder,
                    strategy=strategy,
                    k=args.k,
                    candidates=args.candidates,
                    reranker=reranker if use_rerank else None,
                )
                latency = (time.perf_counter() - start) * 1000
                p = access_params(principal)
                leaks = [
                    r["chunk_id"]
                    for r in chunk_rows(conn, [f.chunk_id for f in found])
                    if r["tenant_id"] not in p["allowed_tenants"]
                    or r["access_level"] not in p["allowed_levels"]
                ]
                rows.append(
                    {
                        "case_id": c.id,
                        "category": c.category,
                        "question": c.question,
                        "expected": c.expected_doc_ids,
                        "doc_ids": [f.doc_id for f in found],
                        "chunk_ids": [f.chunk_id for f in found],
                        "latency_ms": latency,
                        "leaks": leaks,
                    }
                )
            configs[name] = {"summary": summarize(rows), "rows": rows}
            x = configs[name]["summary"]
            print(
                f"{name:<17} hit@1={x['hit@1']:.0%} hit@5={x['hit@5']:.0%} mrr={x['mrr']:.2f} "
                f"recall={x['recall@5']:.0%} p50={x['latency_p50_ms']:.0f}ms leaks={x['leaks']}"
            )

    misses: dict[str, dict] = {}
    for c in cases:
        if not c.expected_doc_ids:
            continue
        hits = {
            name: m.hit(
                next(r for r in cfg["rows"] if r["case_id"] == c.id)["doc_ids"], c.expected_doc_ids
            )
            for name, cfg in configs.items()
        }
        if not all(hits.values()):
            misses[c.id] = {"question": c.question, **hits}

    result = {
        "run_id": run_id,
        "k": args.k,
        "candidates": args.candidates,
        "embedder": settings.embedding_model,
        "reranker": settings.reranker_model,
        "cases": len(cases),
        "configs": configs,
        "misses": misses,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{run_id}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    path.with_suffix(".md").write_text(render(result), encoding="utf-8")
    print(f"\nwrote {path.with_suffix('.md')}\n")
    print(render(result))


if __name__ == "__main__":
    main()
