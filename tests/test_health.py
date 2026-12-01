"""/health against the real app wiring (pool + lifespan), no model needed."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings import FakeEmbedder
from app.main import create_app


def test_health_ok_when_db_up(test_db_url):
    settings = Settings(_env_file=None, database_url=test_db_url)
    app = create_app(settings, provider_factory=lambda conn, name: None, embedder=FakeEmbedder())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db": "ok"}
