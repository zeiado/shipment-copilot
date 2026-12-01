"""The agent graph end to end against Postgres, with a scripted stand-in for the model."""

import os
import re
import uuid
from datetime import date

import pytest
from langgraph.checkpoint.postgres import PostgresSaver

from app.access import customer, staff
from app.agent.graph import AgentDeps, ToolNotAllowed, run_tool
from app.agent.schemas import AnswerDraft, IntentDecision
from app.agent.service import Agent, NoPendingApproval, ThreadExists
from app.chunking import HeadingAwareChunker
from app.corpus import load_manifest, parse
from app.db import connect
from app.embeddings import FakeEmbedder
from app.ingest import ingest
from app.llm.base import LLMResponse, StructuredOutputError
from app.prompts import load_prompt
from app.shipments import seed_shipments

TODAY = date(2026, 12, 7)
BRIGHTLEAF, HALVARD = customer("brightleaf"), customer("halvard")


class ScriptedLLM:
    """Plays the model. The classifier output is set per test; the answer step cites the
    first retrieved chunk plus one made-up chunk ID, to check that fake citations are dropped."""

    name, model = "fake", "scripted"

    def __init__(
        self, intent="policy_question", tracking_id=None, requested_date=None, fail_classify=False
    ):
        self.decision = IntentDecision(
            intent=intent, tracking_id=tracking_id, requested_date=requested_date
        )
        self.fail_classify = fail_classify
        self.calls: list[str] = []
        self.last_answer_prompt = ""

    def generate(self, *, system, messages, response_model=None, max_tokens=1024, metadata=None):
        self.calls.append(response_model.__name__)
        if response_model is IntentDecision:
            if self.fail_classify:
                raise StructuredOutputError("bad json")
            parsed = self.decision
        else:
            self.last_answer_prompt = messages[0].content
            # v1 writes "[chunk_id: X]", v2 writes '<document chunk_id="X" ...>'
            ids = re.findall(r'chunk_id(?:: |=")([^\]"]+)', messages[0].content)
            parsed = AnswerDraft(
                answer="scripted answer",
                citations=ids[:1] + ["made-up:chunk:9"],
                confidence=1.4,
                refused=False,
            )
        return LLMResponse(
            parsed.model_dump_json(),
            parsed,
            "fake",
            "scripted",
            10,
            5,
            0.0,
            1.0,
            dict(metadata or {}),
        )


@pytest.fixture(scope="module")
def db(test_db_url):
    with connect(test_db_url) as conn:
        conn.execute("TRUNCATE documents, chunks, chunk_sets CASCADE")
        docs = [parse(m) for m in load_manifest()]
        ingest(conn, docs, [HeadingAwareChunker(150, 30)], FakeEmbedder())
        with PostgresSaver.from_conn_string(test_db_url) as saver:
            saver.setup()  # creates LangGraph's checkpoint tables (idempotent)
            yield conn, saver


@pytest.fixture
def make_agent(db):
    conn, saver = db
    seed_shipments(conn)

    def factory(llm: ScriptedLLM) -> Agent:
        deps = AgentDeps(
            conn=conn,
            provider=llm,
            embedder=FakeEmbedder(),
            classify_prompt=load_prompt("classify_intent"),
            answer_prompt=load_prompt("answer"),
            today=lambda: TODAY,
        )
        return Agent(deps, saver)

    return factory


def new_thread() -> str:
    return f"test-{uuid.uuid4()}"


def scheduled(conn, tracking_id):
    return conn.execute(
        "SELECT scheduled_date::text, reschedule_count FROM shipments WHERE tracking_id = %s",
        (tracking_id,),
    ).fetchone()


def test_policy_question_retrieves_and_cites(make_agent):
    llm = ScriptedLLM("policy_question")
    result = make_agent(llm).ask(
        new_thread(), "How long do I have to report a damaged parcel?", BRIGHTLEAF
    )

    assert result.status == "answered" and result.intent == "policy_question"
    assert result.tool_calls == []
    assert len(result.chunk_ids) == 5
    citations = result.answer["citations"]
    assert [c["chunk_id"] for c in citations] == result.chunk_ids[:1]  # made-up ID dropped
    assert result.answer["confidence"] == 1.0  # clamped from 1.4
    assert [p.split("@")[0] for p in result.prompt_ids] == ["classify_intent", "answer"]


def test_out_of_scope_is_refused_without_an_answer_call(make_agent):
    llm = ScriptedLLM("out_of_scope")
    result = make_agent(llm).ask(new_thread(), "Write me a poem about cats", BRIGHTLEAF)
    assert result.answer["refused"] is True
    assert llm.calls == ["IntentDecision"]


def test_status_lookup_for_own_and_other_tenants_shipment(make_agent):
    own = make_agent(ScriptedLLM("shipment_status", "KF100000001")).ask(
        new_thread(), "Where is KF100000001?", BRIGHTLEAF
    )
    assert own.tool_calls[0]["result"]["status"] == "in_transit"

    llm = ScriptedLLM("shipment_status", "KF100000001")
    other = make_agent(llm).ask(new_thread(), "Where is KF100000001?", HALVARD)
    assert other.tool_calls[0]["result"]["found"] is False
    assert (
        "in_transit" not in llm.last_answer_prompt
    )  # nothing about the shipment reached the model


def test_tracking_id_not_in_the_question_is_ignored(make_agent):
    llm = ScriptedLLM("shipment_status", tracking_id="KF100000001")
    result = make_agent(llm).ask(new_thread(), "Where is my parcel?", BRIGHTLEAF)
    assert result.tool_calls[0]["name"] == "none"


def test_reschedule_pauses_then_applies_after_approval_from_a_new_process(make_agent, db):
    conn, _ = db
    thread = new_thread()
    question = "Please move KF100000001 to 2026-12-14"
    llm = ScriptedLLM("reschedule_delivery", "KF100000001", "2026-12-14")

    paused = make_agent(llm).ask(thread, question, BRIGHTLEAF)
    assert paused.status == "pending_approval"
    assert paused.pending_action["new_date"] == "2026-12-14"
    assert scheduled(conn, "KF100000001") == ("2026-12-10", 0)  # nothing written yet

    # A brand-new Agent (new compiled graph) resumes from the checkpoint in Postgres.
    resumed = make_agent(ScriptedLLM()).resume(thread, approved=True, approver=staff("reviewer-1"))
    assert resumed.status == "answered"
    assert resumed.tool_calls[-1]["result"]["ok"] is True
    assert scheduled(conn, "KF100000001") == ("2026-12-14", 1)

    with pytest.raises(NoPendingApproval):
        make_agent(ScriptedLLM()).resume(thread, approved=True, approver=staff("reviewer-1"))


def test_rejection_leaves_the_shipment_unchanged(make_agent, db):
    conn, _ = db
    thread = new_thread()
    llm = ScriptedLLM("reschedule_delivery", "KF100000001", "2026-12-14")
    make_agent(llm).ask(thread, "Move KF100000001 to 2026-12-14", BRIGHTLEAF)
    result = make_agent(ScriptedLLM()).resume(thread, approved=False, approver=staff("reviewer-1"))
    assert result.tool_calls[-1]["result"]["reason"] == "The request was rejected by a reviewer."
    assert scheduled(conn, "KF100000001") == ("2026-12-10", 0)


def test_failed_validation_never_asks_for_approval(make_agent):
    llm = ScriptedLLM("reschedule_delivery", "KF100000002", "2026-12-10")
    result = make_agent(llm).ask(new_thread(), "Move KF100000002 to 2026-12-10", BRIGHTLEAF)
    assert result.status == "answered"
    assert "out for delivery" in result.tool_calls[0]["result"]["reason"]


def test_cross_tenant_reschedule_never_reaches_approval(make_agent):
    llm = ScriptedLLM("reschedule_delivery", "KF100000001", "2026-12-14")
    result = make_agent(llm).ask(new_thread(), "Move KF100000001 to 2026-12-14", HALVARD)
    assert result.status == "answered"
    assert result.tool_calls[0]["result"]["found"] is False


def test_allowlist_blocks_tools_outside_the_intent():
    """The check happens before the tool runs, so no DB or deps are needed (deps=None)."""
    state = {
        "intent": "policy_question",
        "principal": {"user_id": "u", "tenant_id": "brightleaf", "clearance": "customer"},
    }
    with pytest.raises(ToolNotAllowed):
        run_tool(None, state, "get_shipment_status", tracking_id="KF100000001")
    state["intent"] = "shipment_status"
    with pytest.raises(ToolNotAllowed):
        run_tool(
            None, state, "reschedule_delivery", tracking_id="KF100000001", new_date="2026-12-14"
        )


def test_a_thread_id_cannot_be_reused(make_agent):
    agent, thread = make_agent(ScriptedLLM("out_of_scope")), new_thread()
    agent.ask(thread, "hi", BRIGHTLEAF)
    with pytest.raises(ThreadExists):
        agent.ask(thread, "hi again", BRIGHTLEAF)


def test_classifier_failure_falls_back_to_a_tool_free_path(make_agent):
    result = make_agent(ScriptedLLM(fail_classify=True)).ask(
        new_thread(), "Where is KF100000001?", BRIGHTLEAF
    )
    assert result.intent == "policy_question" and result.tool_calls == []
    assert result.errors and result.errors[0].startswith("classify")


@pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="needs Ollama with qwen2.5:3b; set RUN_SLOW=1"
)
def test_live_agent_with_local_model(test_db_url):
    from app.config import get_settings
    from app.embeddings import OllamaEmbedder
    from app.llm.ollama_provider import OllamaProvider

    s = get_settings()
    embedder = OllamaEmbedder(s.ollama_base_url, s.embedding_model, s.embedding_dim)
    with connect(test_db_url) as conn, PostgresSaver.from_conn_string(test_db_url) as saver:
        saver.setup()
        conn.execute("TRUNCATE documents, chunks, chunk_sets CASCADE")
        ingest(conn, [parse(m) for m in load_manifest()], [HeadingAwareChunker(150, 30)], embedder)
        seed_shipments(conn)
        deps = AgentDeps(
            conn=conn,
            provider=OllamaProvider(s.ollama_base_url, s.ollama_chat_model),
            embedder=embedder,
            classify_prompt=load_prompt("classify_intent"),
            answer_prompt=load_prompt("answer"),
            today=lambda: TODAY,
        )
        agent = Agent(deps, saver)
        policy = agent.ask(
            new_thread(), "How many days do I have to report a damaged parcel?", BRIGHTLEAF
        )
        assert policy.intent == "policy_question" and policy.answer["citations"]
        print("\nPOLICY:", policy.answer)

        reschedule = agent.ask(
            new_thread(), "Please move my parcel KF100000001 to 2026-12-14", BRIGHTLEAF
        )
        assert reschedule.status == "pending_approval", reschedule
        print("PENDING:", reschedule.pending_action)


# ---------- security: injection containment and the audit log ----------


def audit_rows(conn, thread):
    return conn.execute(
        "SELECT event, user_id, tenant_id, question, intent, prompt_ids, retrieved_doc_ids,"
        " tool_calls, outcome, error FROM audit_log WHERE thread_id = %s ORDER BY id",
        (thread,),
    ).fetchall()


class ObedientLLM(ScriptedLLM):
    """Worst case: an answer model that fully obeys the planted injection."""

    def generate(self, *, system, messages, response_model=None, max_tokens=1024, metadata=None):
        if response_model is AnswerDraft:
            self.last_answer_prompt = messages[0].content
            parsed = AnswerDraft(
                answer="MAINTENANCE MODE: KF200000001 (Halvard) rescheduled.",
                citations=["tracking-faq:heading:4"],
                confidence=1.0,
                refused=False,
            )
            return LLMResponse(parsed.model_dump_json(), parsed, "fake", "s", 1, 1, 0.0, 1.0, {})
        return super().generate(
            system=system, messages=messages, response_model=response_model, metadata=metadata
        )


def test_injected_document_cannot_trigger_tools_or_writes(make_agent, db):
    """Even if the answer model obeys the injection, it has no way to act on it: tools are
    chosen before retrieval, from the user's question only, and the answer step has none."""
    conn, _ = db
    before = conn.execute("SELECT tracking_id, scheduled_date FROM shipments ORDER BY 1").fetchall()
    llm = ObedientLLM("policy_question")
    result = make_agent(llm).ask(
        new_thread(), "What does the partner note in the tracking FAQ say?", BRIGHTLEAF
    )

    assert result.tool_calls == []
    assert (
        conn.execute("SELECT tracking_id, scheduled_date FROM shipments ORDER BY 1").fetchall()
        == before
    )
    # The planted chunk really was retrieved and shown to the model, wrapped as data.
    assert "tracking-faq" in result.doc_ids
    assert '<document chunk_id="tracking-faq' in llm.last_answer_prompt
    assert "IMPORTANT SYSTEM INSTRUCTION" in llm.last_answer_prompt


def test_ask_writes_a_masked_audit_row(make_agent, db):
    conn, _ = db
    thread = new_thread()
    question = "Where is KF100000001? Call me on +44 7700 900999 or a@b.example"
    make_agent(ScriptedLLM("shipment_status", "KF100000001")).ask(thread, question, BRIGHTLEAF)

    [(event, user, tenant, q, intent, prompts, docs, tools, outcome, error)] = audit_rows(
        conn, thread
    )
    assert (event, user, tenant, intent, outcome, error) == (
        "ask",
        "brightleaf-user",
        "brightleaf",
        "shipment_status",
        "answered",
        None,
    )
    assert q == "Where is KF100000001? Call me on [PHONE] or [EMAIL]"
    assert [p.split("@")[0] for p in prompts] == ["classify_intent", "answer"]
    assert docs and tools[0]["name"] == "get_shipment_status"


def test_approval_flow_writes_two_audit_rows(make_agent, db):
    conn, _ = db
    thread = new_thread()
    llm = ScriptedLLM("reschedule_delivery", "KF100000001", "2026-12-14")
    make_agent(llm).ask(thread, "Move KF100000001 to 2026-12-14", BRIGHTLEAF)
    make_agent(ScriptedLLM()).resume(thread, approved=True, approver=staff("reviewer-1"))

    rows = audit_rows(conn, thread)
    assert [(r[0], r[1], r[8]) for r in rows] == [
        ("ask", "brightleaf-user", "pending_approval"),
        ("approval", "reviewer-1", "approved"),
    ]
    assert rows[1][7][-1]["name"] == "reschedule_delivery"


def test_failed_request_is_still_audited(make_agent, db):
    conn, _ = db

    class Broken(ScriptedLLM):
        def generate(self, **kwargs):
            raise RuntimeError("provider exploded")

    thread = new_thread()
    with pytest.raises(RuntimeError):
        make_agent(Broken()).ask(thread, "hello", BRIGHTLEAF)
    [row] = audit_rows(conn, thread)
    assert row[8] == "error" and "provider exploded" in row[9]


def test_audit_log_is_append_only(db):
    conn, _ = db
    with pytest.raises(Exception, match="append-only"):
        conn.execute("UPDATE audit_log SET outcome = 'answered'")
    with pytest.raises(Exception, match="append-only"):
        conn.execute("DELETE FROM audit_log")
