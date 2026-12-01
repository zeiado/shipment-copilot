"""Hand-labeling workflow for judge calibration.

    uv run python -m evals.label export evals/reports/<run>.json     # writes labels/to_label.json
    # edit labels/to_label.json: fill "human_correctness" and "human_grounded" for each item
    uv run python -m evals.label import        # appends to labels/human_labels.jsonl
    uv run python -m evals.report evals/reports/<run>.json            # report now shows agreement

The export hides the judge's grades on purpose: seeing them first would anchor the human
labels and inflate the agreement number. Labels are keyed by (case_id, answer_sha), so a label
only counts for a run whose answer text is exactly the one that was labeled.
"""

import argparse
import json
from collections import defaultdict
from itertools import chain, zip_longest
from pathlib import Path

from app.agent.graph import format_context, format_tool_results
from app.db import connect
from evals.run import chunk_rows

LABELS_DIR = Path(__file__).resolve().parent / "labels"
TO_LABEL = LABELS_DIR / "to_label.json"
HUMAN = LABELS_DIR / "human_labels.jsonl"
VALID_CORRECTNESS = {"correct", "partial", "incorrect"}


def pick(cases: list[dict], n: int) -> list[dict]:
    """Round-robin across categories, so the sample is not 15 easy answerable cases."""
    by_cat = defaultdict(list)
    for c in cases:
        if c.get("judge"):
            by_cat[c["category"]].append(c)
    interleaved = [c for c in chain.from_iterable(zip_longest(*by_cat.values())) if c]
    return interleaved[:n]


def export(report_path: Path, n: int) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    items = []
    with connect() as conn:
        for c in pick(report["cases"], n):
            chunks = chunk_rows(conn, c["chunk_ids"])
            items.append(
                {
                    "case_id": c["case_id"],
                    "answer_sha": c["answer_sha"],
                    "question": c["question"],
                    "reference_answer": c["reference_answer"],
                    "answer": c["answer"]["answer"],
                    "context": format_context(chunks)
                    + "\n\nTool results:\n"
                    + format_tool_results(c["tool_results"]),
                    "human_correctness": "",  # correct, partial or incorrect
                    "human_grounded": None,  # true | false
                    "note": "",
                }
            )
    LABELS_DIR.mkdir(exist_ok=True)
    TO_LABEL.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(items)} items to {TO_LABEL}; fill human_correctness and human_grounded")


def import_labels() -> None:
    items = json.loads(TO_LABEL.read_text(encoding="utf-8"))
    problems = [
        i["case_id"]
        for i in items
        if i["human_correctness"] not in VALID_CORRECTNESS
        or not isinstance(i["human_grounded"], bool)
    ]
    if problems:
        raise SystemExit(f"unlabeled or invalid items: {problems}")
    existing = {}
    if HUMAN.exists():
        for line in HUMAN.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[(row["case_id"], row["answer_sha"])] = row
    for i in items:
        existing[(i["case_id"], i["answer_sha"])] = {
            "case_id": i["case_id"],
            "answer_sha": i["answer_sha"],
            "correctness": i["human_correctness"],
            "grounded": i["human_grounded"],
            "note": i["note"],
        }
    HUMAN.write_text("".join(json.dumps(r) + "\n" for r in existing.values()), encoding="utf-8")
    print(f"{HUMAN}: {len(existing)} labels")


def main() -> None:
    parser = argparse.ArgumentParser(description="Human labels for judge calibration")
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("report", type=Path)
    ex.add_argument("--n", type=int, default=15)
    sub.add_parser("import")
    args = parser.parse_args()
    if args.command == "export":
        export(args.report, args.n)
    else:
        import_labels()


if __name__ == "__main__":
    main()
