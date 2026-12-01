"""Hybrid retrieval: vector search + keyword search, merged with reciprocal rank fusion (RRF),
then optionally reranked by a cross-encoder.

    uv run python -m app.retrieval "how long do I have to report damage?" --as brightleaf
    uv run python -m app.retrieval "BL-2026-01" --as brightleaf --rerank

Why both searches: vectors match meaning ("parcel arrived broken" ~ "damaged parcel"), but
they are weak on exact tokens such as contract codes and numbers. Keyword search is the
opposite. RRF merges the two ranked lists without having to make their scores comparable.
"""

import argparse
from dataclasses import dataclass, replace

import psycopg

from app.access import ACCESS_CLAUSE, Principal, access_params, anonymous, customer, staff
from app.config import get_settings
from app.db import connect, to_vector_literal
from app.embeddings import Embedder, FakeEmbedder, OllamaEmbedder
from app.rerank import CrossEncoderReranker, Reranker
from app.tracing import get_tracer

RRF_K = 60  # the constant from the original RRF paper; damps the advantage of rank 1 vs 2


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str | None
    content: str
    vector_rank: int | None  # 1-based rank in the vector list, None if not in it
    keyword_rank: int | None  # 1-based rank in the keyword list, None if not in it
    rrf_score: float
    rerank_score: float | None = None

    @property
    def passage(self) -> str:
        """What the reranker and, later, the LLM read: content with its document context."""
        where = self.title if not self.heading else f"{self.title} > {self.heading}"
        return f"{where}\n{self.content}"


# The ORDER BY must be the bare distance operator, ascending, with a LIMIT, or Postgres
# cannot use the HNSW index (pgvector README).
VECTOR_SQL = f"""
    SELECT c.chunk_id
    FROM chunks c
    WHERE c.strategy = %(strategy)s AND {ACCESS_CLAUSE}
    ORDER BY c.embedding <=> %(query_vector)s::vector
    LIMIT %(n)s
"""

# plainto_tsquery joins words with AND (&). For a natural-language question that is far too
# strict: every word would have to appear in the chunk. Swapping & for | (OR) and ranking by
# ts_rank_cd lets chunks that match more words rank higher. The casted text is already
# normalised (stop words removed, stemmed), so the cast does not re-process it. A query of
# only stop words gives '' -> NULL -> no keyword matches, which is the right result.
KEYWORD_SQL = f"""
    SELECT c.chunk_id
    FROM chunks c,
         (SELECT NULLIF(replace(plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | '), '')
                 ::tsquery AS q) AS query
    WHERE c.strategy = %(strategy)s AND {ACCESS_CLAUSE} AND c.tsv @@ query.q
    ORDER BY ts_rank_cd(c.tsv, query.q, 1) DESC, c.chunk_id
    LIMIT %(n)s
"""

# Defence in depth: the access clause is applied again when fetching chunk content, so even a
# bug in the ranking code could not return text the principal may not see.
DETAILS_SQL = f"""
    SELECT c.chunk_id, c.doc_id, c.title, c.heading, c.content
    FROM chunks c
    WHERE c.chunk_id = ANY(%(chunk_ids)s) AND {ACCESS_CLAUSE}
"""


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """score(item) = sum over lists of 1 / (k + rank), with rank starting at 1.

    Uses only positions, never raw scores, so a cosine distance and a ts_rank value never
    have to be put on the same scale. An item near the top of both lists beats an item at
    the very top of only one.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search(
    conn: psycopg.Connection,
    query: str,
    query_vector: list[float],
    principal: Principal,
    *,
    strategy: str,
    candidates: int,
    limit: int,
) -> list[RetrievedChunk]:
    params = {
        **access_params(principal),
        "strategy": strategy,
        "query_vector": to_vector_literal(query_vector),
        "query_text": query,
        "n": candidates,
    }
    with conn.transaction():
        # pgvector >= 0.8: with a WHERE filter, an HNSW scan can run out of candidates and
        # return fewer rows than LIMIT. Iterative scans keep scanning until LIMIT is met.
        # relaxed_order may return rows slightly out of distance order; that is fine here,
        # because only the rank order of the returned list feeds RRF, and SET LOCAL limits
        # the setting to this transaction.
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        vector_ids = [r[0] for r in conn.execute(VECTOR_SQL, params).fetchall()]
        keyword_ids = [r[0] for r in conn.execute(KEYWORD_SQL, params).fetchall()]

    fused = reciprocal_rank_fusion([vector_ids, keyword_ids])
    top_ids = sorted(fused, key=lambda cid: (-fused[cid], cid))[:limit]
    rows = conn.execute(DETAILS_SQL, {**access_params(principal), "chunk_ids": top_ids}).fetchall()
    by_id = {r[0]: r for r in rows}

    vector_rank = {cid: i for i, cid in enumerate(vector_ids, start=1)}
    keyword_rank = {cid: i for i, cid in enumerate(keyword_ids, start=1)}
    return [
        RetrievedChunk(
            chunk_id=cid,
            doc_id=by_id[cid][1],
            title=by_id[cid][2],
            heading=by_id[cid][3],
            content=by_id[cid][4],
            vector_rank=vector_rank.get(cid),
            keyword_rank=keyword_rank.get(cid),
            rrf_score=fused[cid],
        )
        for cid in top_ids
        if cid in by_id
    ]


def rerank(reranker: Reranker, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    scores = reranker.score(query, [c.passage for c in chunks])
    scored = [replace(c, rerank_score=s) for c, s in zip(chunks, scores, strict=True)]
    # sorted() is stable: equal scores keep their RRF order.
    return sorted(scored, key=lambda c: -c.rerank_score)


def retrieve(
    conn: psycopg.Connection,
    query: str,
    principal: Principal,
    embedder: Embedder,
    *,
    strategy: str = "heading",
    k: int = 5,
    candidates: int = 20,
    reranker: Reranker | None = None,
) -> list[RetrievedChunk]:
    """Top-k chunks the principal is allowed to see.

    Without a reranker, the top k by RRF. With one, the top `candidates` by RRF are re-scored
    and the top k of the new order are returned.
    """
    tracer = get_tracer()
    with tracer.observation(
        "retrieval",
        as_type="retriever",
        input={"query": query, "strategy": strategy, "k": k, "tenant": principal.tenant_id},
    ) as obs:
        chunks = hybrid_search(
            conn,
            query,
            embedder.embed_query(query),
            principal,
            strategy=strategy,
            candidates=candidates,
            limit=candidates if reranker else k,
        )
        if reranker:
            with tracer.observation(
                "rerank", input={"model": reranker.name, "candidates": len(chunks)}
            ) as rr:
                chunks = rerank(reranker, query, chunks)
                rr.update(output=[(c.chunk_id, round(c.rerank_score, 3)) for c in chunks[:k]])
        top = chunks[:k]
        obs.update(
            output=[
                {"chunk_id": c.chunk_id, "vec": c.vector_rank, "kw": c.keyword_rank} for c in top
            ]
        )
    return top


PRINCIPALS = {
    "public": anonymous,
    "brightleaf": lambda: customer("brightleaf"),
    "halvard": lambda: customer("halvard"),
    "staff": staff,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid retrieval for one question")
    parser.add_argument("query")
    parser.add_argument("--as", dest="who", choices=list(PRINCIPALS), default="public")
    parser.add_argument("--strategy", choices=["fixed", "heading"], default="heading")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--embedder", choices=["ollama", "fake"], default="ollama")
    args = parser.parse_args()

    s = get_settings()
    embedder: Embedder = (
        OllamaEmbedder(s.ollama_base_url, s.embedding_model, s.embedding_dim)
        if args.embedder == "ollama"
        else FakeEmbedder(s.embedding_dim)
    )
    reranker = CrossEncoderReranker(s.reranker_model) if args.rerank else None
    with connect() as conn:
        results = retrieve(
            conn,
            args.query,
            PRINCIPALS[args.who](),
            embedder,
            strategy=args.strategy,
            k=args.k,
            reranker=reranker,
        )
    for i, c in enumerate(results, start=1):
        rr = f" rerank={c.rerank_score:.2f}" if c.rerank_score is not None else ""
        print(
            f"{i}. {c.chunk_id}  rrf={c.rrf_score:.4f}{rr}  "
            f"vec#={c.vector_rank} kw#={c.keyword_rank}\n   {c.passage[:160]!r}"
        )


if __name__ == "__main__":
    main()
