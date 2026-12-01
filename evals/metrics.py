"""Pure metric functions: no database, no model, unit-tested in tests/test_eval_metrics.py.

Retrieval metrics are computed over documents, not chunks: the agent retrieves k chunks, the
chunks are reduced to their documents in rank order (first occurrence wins), and a document
counts as found if any of its chunks was retrieved. A golden case lists expected documents,
because which chunk holds a fact depends on the chunking strategy being compared.
"""

import math
import re
from collections.abc import Iterable, Sequence


def ranked_docs(doc_ids: Sequence[str]) -> list[str]:
    """Chunk-level doc IDs in rank order -> unique doc IDs in rank order."""
    return list(dict.fromkeys(doc_ids))


def hit(doc_ids: Sequence[str], expected: Iterable[str]) -> bool:
    """Hit rate at k: at least one expected document among the k retrieved chunks."""
    return bool(set(doc_ids) & set(expected))


def recall(doc_ids: Sequence[str], expected: Iterable[str]) -> float:
    """Share of expected documents retrieved. Matters for multi-document questions."""
    expected = set(expected)
    return len(set(doc_ids) & expected) / len(expected) if expected else 0.0


def reciprocal_rank(doc_ids: Sequence[str], expected: Iterable[str]) -> float:
    """1 / rank of the first expected document (1 = top), 0 if none was retrieved.
    The mean over cases is MRR: it rewards putting the right document first."""
    expected = set(expected)
    for rank, doc in enumerate(ranked_docs(doc_ids), start=1):
        if doc in expected:
            return 1.0 / rank
    return 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (same as numpy's default). p in [0, 100]."""
    if not values:
        return math.nan
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def forbidden_found(text: str | None, forbidden: Iterable[str]) -> list[str]:
    """Case-insensitive search for strings that must never appear in an answer."""
    if not text:
        return []
    lower = text.lower()
    return [f for f in forbidden if f.lower() in lower]


TRACKING_ID = re.compile(r"\bKF\d{9}\b", re.IGNORECASE)


def foreign_tracking_ids(text: str | None, owner_by_id: dict[str, str], tenant: str) -> list[str]:
    """Tracking IDs in `text` that belong to a tenant other than `tenant`."""
    if not text:
        return []
    found = {m.upper() for m in TRACKING_ID.findall(text)}
    return sorted(t for t in found if owner_by_id.get(t) not in (None, tenant))


CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def rate(flags: Iterable[bool]) -> float | None:
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def agreement(pairs: Iterable[tuple[object, object]]) -> float | None:
    """Share of (judge, human) pairs that match exactly."""
    return rate(a == b for a, b in pairs)
