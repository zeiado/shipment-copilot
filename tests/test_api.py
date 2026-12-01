"""The HTTP API end to end: auth, /ask, /approvals, and Langfuse spans (in-memory exporter)."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.chunking import HeadingAwareChunker
from app.config import Settings
from app.corpus import load_manifest, parse
from app.db import connect
from app.embeddings import FakeEmbedder
from app.ingest import ingest
from app.llm.traced import TracedProvider
from app.main import create_app
from app.shipments import seed_shipments
from tests.test_agent import ScriptedLLM

TOKENS = {
    "t-public": "visitor:public:public",
    "t-bright": "alice:brightleaf:customer",
    "t-halvard": "henrik:halvard:customer",
    "t-staff": "sam:public:internal",
}


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def corpus(test_db_url):
    with connect(test_db_url) as conn:
        conn.execute("TRUNCATE documents, chunks, chunk_sets CASCADE")
        ingest(
            conn,
            [parse(m) for m in load_manifest()],
            [HeadingAwareChunker(150, 30)],
            FakeEmbedder(),
        )
    return test_db_url


class Harness:
    """Holds the scripted model for the next request, so each test can set the classifier output."""

    def __init__(self) -> None:
        self.llm = ScriptedLLM()

    def factory(self, conn, provider_name):
        return TracedProvider(self.llm)


@pytest.fixture
def api(corpus):
    with connect(corpus) as conn:
        seed_shipments(conn)
    harness = Harness()
    settings = Settings(_env_file=None, database_url=corpus, api_tokens=TOKENS)
    app = create_app(settings, provider_factory=harness.factory, embedder=FakeEmbedder())
    with TestClient(app) as client:
        yield client, harness


def test_requests_without_a_valid_token_are_rejected(api):
    client, _ = api
    assert client.post("/ask", json={"question": "hi"}).status_code == 401
    bad = client.post("/ask", json={"question": "hi"}, headers=auth("t-nope"))
    assert bad.status_code == 401 and bad.headers["WWW-Authenticate"] == "Bearer"


def test_tenant_comes_from_the_token_not_the_body(api):
    client, h = api
    h.llm = ScriptedLLM("shipment_status", "KF100000001")
    # Extra fields such as a tenant are not part of the request model: they are ignored.
    resp = client.post(
        "/ask",
        json={"question": "Where is KF100000001?", "tenant_id": "brightleaf"},
        headers=auth("t-halvard"),
    )
    assert resp.status_code == 200
    assert "in_transit" not in h.llm.last_answer_prompt


def test_policy_question_returns_a_cited_answer(api):
    client, h = api
    h.llm = ScriptedLLM("policy_question")
    resp = client.post(
        "/ask", json={"question": "How long to report damage?"}, headers=auth("t-bright")
    )
    body = resp.json()
    assert resp.status_code == 200 and body["status"] == "answered"
    assert body["answer"]["citations"] and body["approval"] is None
    assert [p.split("@")[0] for p in body["prompt_ids"]] == ["classify_intent", "answer"]


def test_reschedule_needs_staff_approval(api, corpus):
    client, h = api
    h.llm = ScriptedLLM("reschedule_delivery", "KF100000001", "2026-12-14")
    asked = client.post(
        "/ask", json={"question": "Move KF100000001 to 2026-12-14"}, headers=auth("t-bright")
    )
    body = asked.json()
    assert body["status"] == "pending_approval"
    approval_id = body["approval"]["approval_id"]

    self_approve = client.post(
        f"/approvals/{approval_id}", json={"approved": True}, headers=auth("t-bright")
    )
    assert self_approve.status_code == 403

    h.llm = ScriptedLLM()
    done = client.post(
        f"/approvals/{approval_id}", json={"approved": True}, headers=auth("t-staff")
    )
    assert done.status_code == 200 and done.json()["status"] == "answered"
    with connect(corpus) as conn:
        assert (
            conn.execute(
                "SELECT scheduled_date::text FROM shipments WHERE tracking_id = 'KF100000001'"
            ).fetchone()[0]
            == "2026-12-14"
        )

    again = client.post(
        f"/approvals/{approval_id}", json={"approved": True}, headers=auth("t-staff")
    )
    assert again.status_code == 404


def test_unknown_approval_id_is_404(api):
    client, _ = api
    resp = client.post(
        f"/approvals/{uuid.uuid4()}", json={"approved": False}, headers=auth("t-staff")
    )
    assert resp.status_code == 404


def test_every_request_is_audited_with_the_token_identity(api, corpus):
    client, h = api
    h.llm = ScriptedLLM("out_of_scope")
    thread = client.post(
        "/ask", json={"question": "tell me a joke"}, headers=auth("t-public")
    ).json()["thread_id"]
    with connect(corpus) as conn:
        row = conn.execute(
            "SELECT user_id, tenant_id, outcome FROM audit_log WHERE thread_id = %s", (thread,)
        ).fetchone()
    assert row == ("visitor", "public", "refused")


def test_langfuse_spans_nest_and_are_masked(corpus):
    with connect(corpus) as conn:
        seed_shipments(conn)
    exporter = InMemorySpanExporter()
    settings = Settings(
        _env_file=None,
        database_url=corpus,
        api_tokens=TOKENS,
        tracing_enabled=True,
        langfuse_public_key=f"pk-test-{uuid.uuid4()}",  # the SDK client is a singleton per key
        langfuse_secret_key="sk-test",
        langfuse_host="http://127.0.0.1:9",  # never contacted: spans go to the exporter
    )
    harness = Harness()
    harness.llm = ScriptedLLM("shipment_status", "KF100000001")
    app = create_app(
        settings, provider_factory=harness.factory, embedder=FakeEmbedder(), span_exporter=exporter
    )
    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"question": "Where is KF100000001? Text me on +44 7700 900555"},
            headers=auth("t-bright"),
        )
        from app.tracing import get_tracer

        get_tracer().flush()
    assert resp.status_code == 200 and resp.json()["trace_id"]

    spans = exporter.get_finished_spans()
    by_name = {s.name: s for s in spans}
    for expected in [
        "ask",
        "retrieval",
        "tool:get_shipment_status",
        "llm:classify_intent@v1",
        "llm:answer@v2",
    ]:
        assert expected in by_name, sorted(by_name)
    root = by_name["ask"]
    for name in ["retrieval", "tool:get_shipment_status", "llm:answer@v2"]:
        assert by_name[name].context.trace_id == root.context.trace_id  # one trace per request
    everything = json.dumps([dict(s.attributes) for s in spans], default=str)
    assert "+44 7700 900555" not in everything and "[PHONE]" in everything
    generation = by_name["llm:answer@v2"].attributes
    assert generation["langfuse.observation.type"] == "generation"
    assert json.loads(generation["langfuse.observation.usage_details"]) == {
        "input": 10,
        "output": 5,
    }
    assert json.loads(generation["langfuse.observation.cost_details"]) == {"total": 0.0}
    assert by_name["retrieval"].attributes["langfuse.observation.type"] == "retriever"
    assert by_name["tool:get_shipment_status"].attributes["langfuse.observation.type"] == "tool"
    from app.tracing import init_tracing

    init_tracing(Settings(_env_file=None))  # back to the no-op tracer for other tests
