import os

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from app.config import get_settings
from app.db import connect, init_schema

TEST_DB = "copilot_test"


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """A separate `copilot_test` database, so tests never touch ingested dev data.

    Skips when Postgres is not running locally. CI sets REQUIRE_DB=1, which turns the skip into
    a failure: a CI run that silently skipped every DB test would look green and prove nothing.
    """
    base = get_settings().database_url
    try:
        admin = psycopg.connect(base, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError as exc:
        if os.environ.get("REQUIRE_DB") == "1":
            raise
        pytest.skip(f"Postgres not available: {exc}")
    with admin:
        exists = admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,))
        if exists.fetchone() is None:
            admin.execute(f"CREATE DATABASE {TEST_DB}")
    url = make_conninfo(base, dbname=TEST_DB)
    with connect(url) as conn:
        init_schema(conn)
    return url


@pytest.fixture
def db(test_db_url):
    with connect(test_db_url) as conn:
        conn.execute("TRUNCATE documents, chunks, chunk_sets CASCADE")
        yield conn
