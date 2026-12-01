"""Database connection and schema setup.

uv run python -m app.db init
"""

import argparse
from pathlib import Path

import psycopg

from app.config import get_settings

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def connect(url: str | None = None) -> psycopg.Connection:
    """Autocommit connection. Code that needs atomicity opens `with conn.transaction():`
    explicitly. Without autocommit, psycopg would open a transaction implicitly on the first
    query, and a later `conn.transaction()` would become a savepoint inside it instead of a
    real commit.

    connect_timeout makes a wrong host fail in seconds instead of hanging on the OS default.
    """
    return psycopg.connect(url or get_settings().database_url, autocommit=True, connect_timeout=5)


def init_schema(conn: psycopg.Connection) -> None:
    # Without parameters, psycopg can send several statements in one execute().
    conn.execute(SCHEMA_PATH.read_text(encoding="utf-8"))


def to_vector_literal(values: list[float]) -> str:
    """pgvector's text format, '[0.1,0.2,...]'. Used with a `%s::vector` cast in SQL."""
    return "[" + ",".join(f"{x:.7g}" for x in values) + "]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Database utilities")
    parser.add_argument("command", choices=["init"])
    parser.parse_args()
    with connect() as conn:
        init_schema(conn)
    print("schema applied")


if __name__ == "__main__":
    main()
