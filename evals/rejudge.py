"""Re-grade an existing run's answers with another judge, without re-running the agent.

    uv run python -m evals.rejudge evals/reports/<run>.json               # judge from baseline.toml
    uv run python -m evals.rejudge evals/reports/<run>.json --judge-config haiku

The answers (and their answer_sha) are unchanged, so human labels apply to both reports and
the two judges can be calibrated against the same ground truth. The new report keeps the
previous verdict per case under `judge_previous`.
"""

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.db import connect
from app.prompts import load_prompt
from evals import metrics as m
from evals.dataset import load_golden
from evals.report import render
from evals.run import build_judge, chunk_rows, judge_answer, load_config
from evals.scoring import aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-judge an eval report")
    parser.add_argument("report", type=Path)
    parser.add_argument("--judge-config", default="baseline")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    judge_cfg = load_config(args.judge_config)["judge"]
    cases = {c.id: c for c in load_golden()}
    settings = get_settings()
    prompt = load_prompt("judge", judge_cfg.get("prompt", "latest"))

    with connect() as conn:
        judge = build_judge(settings, conn, judge_cfg)
        pairs = []
        for rec in report["cases"]:
            if "judge" not in rec:
                continue
            case = cases[rec["case_id"]]
            old = rec["judge"]
            new = judge_answer(
                judge,
                prompt,
                case,
                rec["answer"]["answer"],
                chunk_rows(conn, rec["chunk_ids"]),
                rec["tool_results"],
            )
            rec["judge_previous"] = old
            rec["judge"] = new
            rec["judge_usage"] = judge.take_usage()
            rec["checks"]["correctness"] = new["correctness"]
            rec["checks"]["grounded"] = new["grounded"]
            pairs.append((old["correctness"], new["correctness"]))
            print(f"{rec['case_id']:<4} {old['correctness']:<9} -> {new['correctness']}")

    label = judge_cfg["model"].replace("/", "_")
    report["run_id"] = f"{report['run_id']}+judge-{label}"
    report["judge_model"] = f"{judge.name}/{judge.model}"
    report["config"]["judge"] = judge_cfg
    report["prompt_ids"] = sorted(
        {p for p in report["prompt_ids"] if "judge@" not in p} | {prompt.id}
    )
    report["metrics"] = aggregate(report["cases"])
    out = args.report.with_name(f"{report['run_id']}.json")
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    out.with_suffix(".md").write_text(render(report), encoding="utf-8")
    print(
        f"\njudge-vs-judge agreement on correctness: {m.agreement(pairs):.0%} (n={len(pairs)})"
        f"\nwrote {out.with_suffix('.md')}"
    )


if __name__ == "__main__":
    main()
