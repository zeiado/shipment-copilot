"""Embedders turn text into fixed-length vectors. Similar meaning -> nearby vectors.

OllamaEmbedder calls a local model. FakeEmbedder is deterministic and offline, for tests and CI.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

import httpx2


class Embedder(Protocol):
    model: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Calls Ollama's POST /api/embed, which takes a list of inputs and returns `embeddings`.

    nomic-embed-text was trained with task prefixes: documents are embedded as
    "search_document: ..." and queries as "search_query: ...". Leaving them out quietly lowers
    retrieval quality, so the prefixes are applied here rather than left to callers.
    """

    def __init__(self, base_url: str, model: str, dim: int, batch_size: int = 16) -> None:
        self.model, self.dim, self._batch_size = model, dim, batch_size
        self._client = httpx2.Client(base_url=base_url, timeout=120.0)
        nomic = model.startswith("nomic-embed-text")
        self._doc_prefix = "search_document: " if nomic else ""
        self._query_prefix = "search_query: " if nomic else ""

    def _embed(self, inputs: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(inputs), self._batch_size):
            batch = list(inputs[i : i + self._batch_size])
            # truncate=False: fail loudly if a chunk is longer than the model's context,
            # instead of silently embedding only its beginning.
            resp = self._client.post(
                "/api/embed", json={"model": self.model, "input": batch, "truncate": False}
            )
            resp.raise_for_status()
            vectors.extend(resp.json()["embeddings"])
        for v in vectors:
            if len(v) != self.dim:
                raise ValueError(f"{self.model} returned {len(v)} dims, expected {self.dim}")
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]


class FakeEmbedder:
    """Feature hashing: each word adds +1 or -1 to one of `dim` slots, then the vector is
    L2-normalised. Texts that share words get a high cosine similarity, which is enough to
    test retrieval plumbing without a model. It has no notion of synonyms or meaning.
    """

    model = "fake-hash"

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v))
        if norm == 0:
            v[0] = 1.0  # pgvector cosine distance is undefined for the zero vector
            return v
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
