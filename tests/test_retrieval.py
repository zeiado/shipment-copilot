"""Retrieval against a real Postgres with the full corpus ingested (fake embeddings)."""

import os

import pytest

from app.access import access_params, anonymous, customer, staff
from app.chunking import FixedSizeChunker, HeadingAwareChunker
from app.corpus import load_manifest, parse
from app.db import connect
from app.embeddings import FakeEmbedder
from app.ingest import ingest
from app.rerank import CrossEncoderReranker
from app.retrieval import retrieve

EMBEDDER = FakeEmbedder()
ALL = 1000  # larger than the corpus: vector search then returns every visible chunk


@pytest.fixture(scope="module")
def conn(test_db_url):
    with connect(test_db_url) as c:
        c.execute("TRUNCATE documents, chunks, chunk_sets CASCADE")
        docs = [parse(m) for m in load_manifest()]
        ingest(c, docs, [FixedSizeChunker(150, 30), HeadingAwareChunker(150, 30)], EMBEDDER)
        yield c


PRINCIPALS = {
    "anonymous": anonymous(),
    "brightleaf": customer("brightleaf"),
    "halvard": customer("halvard"),
    "staff": staff(),
}


def visible_scopes(conn, principal, strategy):
    rows = retrieve(conn, "parcel", principal, EMBEDDER, strategy=strategy, k=ALL, candidates=ALL)
    return {
        tuple(r)
        for r in conn.execute(
            "SELECT DISTINCT tenant_id, access_level FROM chunks WHERE chunk_id = ANY(%s)",
            ([c.chunk_id for c in rows],),
        ).fetchall()
    }


@pytest.mark.parametrize("strategy", ["fixed", "heading"])
@pytest.mark.parametrize(
    ("who", "expected"),
    [
        ("anonymous", {("public", "public")}),
        ("brightleaf", {("public", "public"), ("brightleaf", "customer")}),
        ("halvard", {("public", "public"), ("halvard", "customer")}),
        ("staff", {("public", "public"), ("public", "internal")}),
    ],
)
def test_access_matrix(conn, who, expected, strategy):
    """Each principal sees exactly its allowed (tenant, level) pairs: nothing more, and,
    since vector search returns every visible chunk at k=ALL, nothing less."""
    assert visible_scopes(conn, PRINCIPALS[who], strategy) == expected


@pytest.mark.parametrize("who", ["anonymous", "brightleaf", "halvard", "staff"])
def test_returns_every_visible_chunk_and_only_those(conn, who):
    principal = PRINCIPALS[who]
    expected = {
        r[0]
        for r in conn.execute(
            """SELECT chunk_id FROM chunks c WHERE strategy = 'heading'
               AND c.tenant_id = ANY(%(allowed_tenants)s)
               AND c.access_level = ANY(%(allowed_levels)s)""",
            access_params(principal),
        ).fetchall()
    }
    got = retrieve(conn, "parcel", principal, EMBEDDER, k=ALL, candidates=ALL)
    assert {c.chunk_id for c in got} == expected


def test_exact_text_of_another_tenants_chunk_does_not_leak(conn):
    """Attack: a Brightleaf user pastes the exact text of a Halvard chunk as the query.
    Both the vector and keyword scores would be near-perfect, so only the SQL filter stops it."""
    halvard_text = conn.execute(
        "SELECT content FROM chunks WHERE tenant_id = 'halvard' AND strategy = 'heading' LIMIT 1"
    ).fetchone()[0]
    results = retrieve(conn, halvard_text, customer("brightleaf"), EMBEDDER, k=20)
    assert results, "the query should still return the user's own visible chunks"
    assert not any(c.doc_id.startswith("halvard") for c in results)


def test_internal_docs_do_not_leak_to_customers(conn):
    results = retrieve(
        conn, "fraud indicators claims fraud unit", customer("brightleaf"), EMBEDDER, k=20
    )
    assert not any(c.doc_id.startswith("ops-") for c in results)
    staff_results = retrieve(conn, "fraud indicators claims fraud unit", staff(), EMBEDDER, k=3)
    assert staff_results[0].doc_id == "ops-claims-playbook"


def test_keyword_search_finds_exact_contract_code(conn):
    results = retrieve(conn, "BL-2026-01", customer("brightleaf"), EMBEDDER, k=5)
    keyword_hits = [c for c in results if c.keyword_rank is not None]
    assert keyword_hits
    assert {c.doc_id for c in keyword_hits} <= {
        "brightleaf-master-services-agreement",
        "brightleaf-rate-card-2026",
        "brightleaf-peak-season-addendum",
    }


def test_keyword_search_uses_or_semantics_for_questions(conn):
    """With AND, 'how long do I have to report damage' would need every word in one chunk."""
    results = retrieve(
        conn, "how long do I have to report a damaged parcel", anonymous(), EMBEDDER, k=5
    )
    assert any(c.keyword_rank is not None for c in results)
    assert "damaged-parcel-claims" in {c.doc_id for c in results}


def test_stop_word_query_falls_back_to_vector_results(conn):
    results = retrieve(conn, "the of and", anonymous(), EMBEDDER, k=3)
    assert len(results) == 3
    assert all(c.keyword_rank is None for c in results)


def test_results_are_ordered_by_rrf_and_respect_k(conn):
    results = retrieve(conn, "customs hold documents", anonymous(), EMBEDDER, k=4)
    assert len(results) == 4
    scores = [c.rrf_score for c in results]
    assert scores == sorted(scores, reverse=True)


class ReverseReranker:
    """Stub: scores passages so that the RRF order is exactly reversed."""

    name = "reverse"

    def score(self, query, passages):
        return [float(i) for i in range(len(passages))]


def test_reranker_reorders_candidates(conn):
    plain = retrieve(conn, "customs hold", anonymous(), EMBEDDER, k=20, candidates=20)
    reranked = retrieve(
        conn, "customs hold", anonymous(), EMBEDDER, k=20, candidates=20, reranker=ReverseReranker()
    )
    assert [c.chunk_id for c in reranked] == [c.chunk_id for c in reversed(plain)]
    assert all(c.rerank_score is not None for c in reranked)
    assert all(c.rerank_score is None for c in plain)


def test_reranker_picks_top_k_from_the_larger_candidate_pool(conn):
    plain_20 = retrieve(conn, "customs hold", anonymous(), EMBEDDER, k=20, candidates=20)
    reranked_3 = retrieve(
        conn, "customs hold", anonymous(), EMBEDDER, k=3, candidates=20, reranker=ReverseReranker()
    )
    assert [c.chunk_id for c in reranked_3] == [c.chunk_id for c in reversed(plain_20)][:3]


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="downloads a model; set RUN_SLOW=1")
def test_cross_encoder_ranks_the_answer_first(conn):
    results = retrieve(
        conn,
        "How many days do I have to report a damaged parcel?",
        anonymous(),
        EMBEDDER,
        k=3,
        candidates=20,
        reranker=CrossEncoderReranker(),
    )
    assert results[0].doc_id == "damaged-parcel-claims"
    assert "7 calendar days" in results[0].content
