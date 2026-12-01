"""Parse, chunk, embed and store the corpus.

    uv run python -m app.ingest                      # both strategies, Ollama embeddings
    uv run python -m app.ingest --strategy heading
    uv run python -m app.ingest --embedder fake      # offline, no Ollama needed

Idempotent: each (document, strategy) has a fingerprint. If it has not changed since the last
run, the document is skipped. If it has, its old chunks are replaced in one transaction, so a
crash halfway never leaves a document with half old and half new chunks.
"""

import argparse
import hashlib
from dataclasses import dataclass

import psycopg

from app.chunking import Chunk, Chunker, get_chunker
from app.config import get_settings
from app.corpus import ParsedDocument, load_manifest, parse
from app.db import connect, init_schema, to_vector_literal
from app.embeddings import Embedder, FakeEmbedder, OllamaEmbedder


@dataclass
class IngestStats:
    strategy: str
    ingested: int = 0
    skipped: int = 0
    chunks: int = 0


def fingerprint(doc: ParsedDocument, chunker: Chunker, embedder: Embedder) -> str:
    """Hash of everything that affects the stored chunks.

    Text alone is not enough: a different chunk size or embedding model must re-chunk, and a
    changed tenant_id or access_level must update the copies stored on each chunk. Otherwise
    a document moved to another tenant would stay visible to its old tenant.
    """
    h = hashlib.sha256()
    for part in (
        doc.text,
        doc.meta.title,
        doc.meta.tenant_id,
        doc.meta.access_level,
        chunker.config_id,
        embedder.model,
    ):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")  # separator, so ("ab", "c") and ("a", "bc") hash differently
    return h.hexdigest()


def embedding_text(doc: ParsedDocument, chunk: Chunk) -> str:
    """Prepend the title and heading so a chunk such as "within 14 calendar days" still says
    which document and section it comes from. Same rule for both strategies; fixed chunks just
    have no heading."""
    header = doc.meta.title if not chunk.heading else f"{doc.meta.title} > {chunk.heading}"
    return f"{header}\n\n{chunk.content}"


def ingest_document(
    conn: psycopg.Connection, doc: ParsedDocument, chunker: Chunker, embedder: Embedder
) -> int | None:
    """Return the number of chunks written, or None if the document was unchanged."""
    fp = fingerprint(doc, chunker, embedder)
    row = conn.execute(
        "SELECT fingerprint FROM chunk_sets WHERE doc_id = %s AND strategy = %s",
        (doc.meta.doc_id, chunker.name),
    ).fetchone()
    if row and row[0] == fp:
        return None

    # Embed before opening the transaction: embedding is slow network work, and holding a
    # transaction open during it would keep row locks for no reason.
    chunks = chunker.chunk(doc)
    vectors = embedder.embed_documents([embedding_text(doc, c) for c in chunks])
    m = doc.meta

    with conn.transaction():
        conn.execute(
            """
            INSERT INTO documents (doc_id, title, source_path, tenant_id, access_level,
                                   contains_injection, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (doc_id) DO UPDATE SET
                title = EXCLUDED.title, source_path = EXCLUDED.source_path,
                tenant_id = EXCLUDED.tenant_id, access_level = EXCLUDED.access_level,
                contains_injection = EXCLUDED.contains_injection, updated_at = now()
            """,
            (m.doc_id, m.title, m.path.name, m.tenant_id, m.access_level, m.contains_injection),
        )
        # Delete-then-insert rather than upsert: if the new version has fewer chunks, an
        # upsert would leave the old extra chunks behind.
        conn.execute(
            "DELETE FROM chunks WHERE doc_id = %s AND strategy = %s", (m.doc_id, chunker.name)
        )
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (chunk_id, doc_id, strategy, ordinal, heading, content,
                                    title, tenant_id, access_level, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                """,
                [
                    (
                        f"{m.doc_id}:{chunker.name}:{c.ordinal}",
                        m.doc_id,
                        chunker.name,
                        c.ordinal,
                        c.heading,
                        c.content,
                        m.title,
                        m.tenant_id,
                        m.access_level,
                        to_vector_literal(v),
                    )
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
        conn.execute(
            """
            INSERT INTO chunk_sets (doc_id, strategy, fingerprint, chunk_count, ingested_at)
            VALUES (%s, %s, %s, %s, now())
            ON CONFLICT (doc_id, strategy) DO UPDATE SET
                fingerprint = EXCLUDED.fingerprint, chunk_count = EXCLUDED.chunk_count,
                ingested_at = now()
            """,
            (m.doc_id, chunker.name, fp, len(chunks)),
        )
    return len(chunks)


def ingest(
    conn: psycopg.Connection,
    docs: list[ParsedDocument],
    chunkers: list[Chunker],
    embedder: Embedder,
) -> list[IngestStats]:
    all_stats = []
    for chunker in chunkers:
        stats = IngestStats(strategy=chunker.name)
        for doc in docs:
            written = ingest_document(conn, doc, chunker, embedder)
            if written is None:
                stats.skipped += 1
            else:
                stats.ingested += 1
                stats.chunks += written
        all_stats.append(stats)
    return all_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the corpus into pgvector")
    parser.add_argument("--strategy", choices=["fixed", "heading", "all"], default="all")
    parser.add_argument("--embedder", choices=["ollama", "fake"], default="ollama")
    args = parser.parse_args()

    s = get_settings()
    names = ["fixed", "heading"] if args.strategy == "all" else [args.strategy]
    chunkers = [get_chunker(n, s.chunk_size_words, s.chunk_overlap_words) for n in names]
    embedder: Embedder = (
        OllamaEmbedder(s.ollama_base_url, s.embedding_model, s.embedding_dim)
        if args.embedder == "ollama"
        else FakeEmbedder(s.embedding_dim)
    )
    docs = [parse(meta) for meta in load_manifest()]

    with connect() as conn:
        init_schema(conn)
        for st in ingest(conn, docs, chunkers, embedder):
            print(f"{st.strategy:8} ingested={st.ingested} skipped={st.skipped} chunks={st.chunks}")


if __name__ == "__main__":
    main()
