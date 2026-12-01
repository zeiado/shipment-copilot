"""Rerankers re-score retrieved chunks by reading the query and each chunk together.

A bi-encoder (our embedding model) embeds the query and each chunk separately and compares
the vectors: fast, because chunk vectors are computed once at ingestion. A cross-encoder
reads (query, chunk) as one input, so it can see how the words in each relate. That makes it
more accurate, but it must run once per pair at query time, so we only use it on the top
~20 fused candidates, never on the whole corpus.
"""

from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage. Higher is more relevant; only the order matters."""
        ...


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder. For the ms-marco models, scores are raw logits
    (unbounded: roughly +6 for a good match, -11 for a bad one), not probabilities."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2") -> None:
        self.name = model_name
        self._model = None  # loaded on first use: importing torch takes seconds

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name, device="cpu")
        scores = self._model.predict([(query, p) for p in passages])
        return [float(s) for s in scores]
