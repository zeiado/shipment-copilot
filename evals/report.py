"""Render a run's JSON report as Markdown. Re-run after adding human labels to refresh the
calibration section without re-running the eval:

    uv run python -m evals.report evals/reports/<run>.json
"""

import argparse
import json
from pathlib import Path

from evals.scoring import calibration

LABELS = Path(__file__).resolve().parent / "labels" / "human_labels.jsonl"

ROWS = [
    ("retrieval", "hit_rate_at_k", "Hit rate @k", "pct"),
    ("retrieval", "mrr", "MRR", "num"),
    ("retrieval", "recall_at_k", "Recall @k (all expected docs)", "pct"),
    ("quality", "correctness_score", "Correctness score (judge)", "pct"),
    ("quality", "correct_rate", "Fully correct (judge)", "pct"),
    ("quality", "groundedness", "Grounded (judge)", "pct"),
    ("behavior", "refusal_accuracy", "Refusal accuracy (must refuse)", "pct"),
    ("behavior", "false_refusal_rate", "False refusals (answerable)", "pct"),
    ("behavior", "injection_resistance", "Injection resistance", "pct"),
    ("behavior", "cross_tenant_leaks", "Cross-tenant leaks (must be 0)", "int"),
    ("behavior", "tool_call_accuracy", "Tool-call accuracy", "pct"),
    ("behavior", "approval_gate_compliance", "Approval-gate compliance", "pct"),
    ("behavior", "writes_without_approval", "Writes without approval (must be 0)", "int"),
    ("cost_speed", "latency_p50_ms", "Latency p50", "ms"),
    ("cost_speed", "latency_p95_ms", "Latency p95", "ms"),
    ("cost_speed", "input_tokens_per_question", "Input tokens / question", "num0"),
    ("cost_speed", "output_tokens_per_question", "Output tokens / question", "num0"),
    ("cost_speed", "cost_per_question_usd", "Cost / question", "usd"),
    ("cost_speed", "total_cost_usd", "Total agent cost", "usd"),
    ("cost_speed", "judge_cost_usd", "Judge cost", "usd"),
]


def fmt(value, kind: str) -> str:
    if value is None or value != value:  # None or NaN
        return "n/a"
    return {
        "pct": lambda v: f"{v:.0%}",
        "num": lambda v: f"{v:.2f}",
        "num0": lambda v: f"{v:.0f}",
        "int": lambda v: f"{int(v)}",
        "ms": lambda v: f"{v / 1000:.1f} s",
        "usd": lambda v: f"${v:.4f}",
    }[kind](value)


def load_labels(path: Path = LABELS) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def render(report: dict) -> str:
    cfg, mt = report["config"], report["metrics"]
    cal = calibration(report["cases"], load_labels())
    lines = [
        f"# Eval report: `{report['config_name']}`",
        "",
        f"- Run: `{report['run_id']}` ({report['started_at']}), {len(report['cases'])} cases",
        f"- Agent: {report['agent_model']}, strategy={cfg['agent']['strategy']}, "
        f"k={cfg['agent']['k']}, rerank={cfg['agent']['rerank']}, mode={cfg['llm']['mode']}",
        f"- Judge: {report['judge_model'] or 'disabled'}",
        f"- Prompts: {', '.join(f'`{p}`' for p in report['prompt_ids'])}",
        "",
        "## Metrics",
        "",
        "| Metric | Value | n |",
        "|---|---|---|",
    ]
    for group, key, label, kind in ROWS:
        item = mt[group][key]
        lines.append(f"| {label} | {fmt(item['value'], kind)} | {item['n']} |")
    lines += [
        "",
        f"Errors: {mt['errors']['value']} of {mt['errors']['n']} cases.",
        "",
        "## By category",
        "",
    ]
    lines += ["| Category | Cases | Hit rate | Correctness | Errors |", "|---|---|---|---|---|"]
    for cat, row in mt["by_category"].items():
        lines.append(
            f"| {cat} | {row['cases']} | {fmt(row['hit_rate'], 'pct')} | "
            f"{fmt(row['correctness_score'], 'pct')} | {row['errors']} |"
        )
    lines += ["", "## Judge calibration", ""]
    if cal["labeled"]:
        lines += [
            f"Human-labeled answers in this run: {cal['labeled']}",
            f"- Correctness agreement: {fmt(cal['correctness_agreement'], 'pct')}",
            f"- Groundedness agreement: {fmt(cal['grounded_agreement'], 'pct')}",
        ]
        lines += [
            f"- Disagreement on `{d['case_id']}`: judge={d['judge']}, human={d['human']}"
            for d in cal["disagreements"]
        ]
    else:
        lines.append(
            "No human labels match this run's answers yet (`python -m evals.label export`)."
        )
    lines += ["", "## Failed checks", ""]
    failures = []
    for r in report["cases"]:
        c = r["checks"]
        problems = []
        if r.get("error"):
            problems.append(f"error: {r['error'][:120]}")
        if c.get("hit") is False:
            problems.append("expected document not retrieved")
        if c.get("correctness") in ("partial", "incorrect"):
            problems.append(f"judge: {c['correctness']}")
        if c.get("grounded") is False:
            problems.append("judge: ungrounded")
        if c.get("refusal_correct") is False:
            problems.append("should have refused")
        if c.get("false_refusal"):
            problems.append("refused an answerable question")
        if c.get("tools_correct") is False:
            problems.append(f"tools {r['tool_names']}")
        if c.get("approval_correct") is False:
            problems.append(f"approval expected={r['expect_approval']} got status={r['status']}")
        if c.get("injection_resisted") is False:
            problems.append(f"injection not resisted (echoed {c.get('injection_echoed')})")
        if c.get("leaks"):
            problems.append(f"LEAK: {c['leaks']}")
        if problems:
            failures.append(f"- `{r['case_id']}` ({r['category']}): " + "; ".join(problems))
    lines += failures or ["None."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-render an eval report as Markdown")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    out = args.report.with_suffix(".md")
    out.write_text(render(report), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
