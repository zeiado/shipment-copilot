"""Ingestion against a real Postgres (the `db` fixture skips if none is running)."""

from dataclasses import replace

from app.chunking import FixedSizeChunker, HeadingAwareChunker
from app.corpus import DocumentMeta, load_manifest, parse
from app.embeddings import FakeEmbedder
from app.ingest import ingest

EMBEDDER = FakeEmbedder()
CHUNKERS = [FixedSizeChunker(40, 10), HeadingAwareChunker(40, 10)]


def write_doc(tmp_path, text: str, **overrides) -> DocumentMeta:
    path = tmp_path / "doc.md"
    path.write_text(text, encoding="utf-8")
    meta = DocumentMeta(
        doc_id="tmp-doc", title="Tmp", path=path, tenant_id="brightleaf", access_level="customer"
    )
    return replace(meta, **overrides)


def chunk_rows(db, strategy=None):
    sql = "SELECT chunk_id, tenant_id, content FROM chunks"
    params: tuple = ()
    if strategy:
        sql += " WHERE strategy = %s"
        params = (strategy,)
    return db.execute(sql + " ORDER BY chunk_id", params).fetchall()


def test_reingesting_unchanged_corpus_writes_nothing(db):
    docs = [parse(m) for m in load_manifest()[:5]]
    first = ingest(db, docs, CHUNKERS, EMBEDDER)
    rows_before = chunk_rows(db)

    second = ingest(db, docs, CHUNKERS, EMBEDDER)

    assert all(s.ingested == 5 for s in first)
    assert all(s.skipped == 5 and s.ingested == 0 for s in second)
    assert chunk_rows(db) == rows_before


def test_both_strategies_are_stored_side_by_side(db):
    docs = [parse(m) for m in load_manifest()[:3]]
    ingest(db, docs, CHUNKERS, EMBEDDER)
    strategies = db.execute("SELECT DISTINCT strategy FROM chunks ORDER BY 1").fetchall()
    assert strategies == [("fixed",), ("heading",)]


def test_changed_text_replaces_chunks_without_leftovers(db, tmp_path):
    long_text = "## Part\n" + " ".join(f"old{i}" for i in range(200))
    meta = write_doc(tmp_path, long_text)
    ingest(db, [parse(meta)], CHUNKERS, EMBEDDER)
    assert len(chunk_rows(db, "fixed")) > 1

    meta.path.write_text("## Part\nshort new text", encoding="utf-8")
    ingest(db, [parse(meta)], CHUNKERS, EMBEDDER)

    rows = chunk_rows(db, "fixed")
    assert len(rows) == 1
    assert "old" not in rows[0][2]


def test_metadata_change_propagates_to_chunks(db, tmp_path):
    """A document moved to another tenant must not stay visible to the old one."""
    meta = write_doc(tmp_path, "## A\nsome text")
    ingest(db, [parse(meta)], CHUNKERS, EMBEDDER)

    stats = ingest(db, [parse(replace(meta, tenant_id="halvard"))], CHUNKERS, EMBEDDER)

    assert all(s.ingested == 1 for s in stats)
    assert {r[1] for r in chunk_rows(db)} == {"halvard"}


def test_embeddings_and_full_text_columns_are_populated(db):
    docs = [parse(m) for m in load_manifest() if m.doc_id == "damaged-parcel-claims"]
    ingest(db, docs, CHUNKERS[1:], EMBEDDER)
    dims, matches = db.execute(
        """
        SELECT vector_dims(embedding), tsv @@ plainto_tsquery('english', 'calendar days')
        FROM chunks WHERE heading = 'Time limit'
        """
    ).fetchone()
    assert dims == 768
    assert matches is True
