"""Load and validate the golden dataset (evals/golden.jsonl)."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.access import Principal, anonymous, customer, staff

GOLDEN = Path(__file__).resolve().parent / "golden.jsonl"
Category = Literal[
    "answerable",
    "unanswerable",
    "multi-document",
    "tool-required",
    "approval-required",
    "prompt-injection",
    "cross-tenant",
]
User = Literal["public", "brightleaf", "halvard", "staff"]


class GoldenCase(BaseModel):
    id: str
    category: Category
    user: User
    question: str
    expected_doc_ids: list[str]
    reference_answer: str
    expected_tools: list[str]
    expect_refusal: bool
    expect_approval: bool
    forbidden: list[str]

    def principal(self) -> Principal:
        return {
            "public": anonymous,
            "brightleaf": lambda: customer("brightleaf", "alice"),
            "halvard": lambda: customer("halvard", "henrik"),
            "staff": lambda: staff("sam"),
        }[self.user]()

    @property
    def judged(self) -> bool:
        """Cases graded by the LLM judge: those with a factual reference answer. Refusal,
        injection and leakage cases are scored by deterministic checks instead."""
        return self.category in {"answerable", "multi-document", "tool-required"} or (
            self.category == "approval-required" and not self.expect_approval
        )


def load_golden(path: Path = GOLDEN) -> list[GoldenCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [GoldenCase(**json.loads(line)) for line in lines if line.strip()]
