"""The agent's public interface: ask a question, then (if needed) resume with a decision.

One thread_id = one question. Every run's state is checkpointed in Postgres under its
thread_id, so a paused reschedule can be approved minutes later, by another process, after a
restart: resume() only needs the thread_id.

Every ask() and resume() writes one audit row, in a `finally` block, so failed requests are
audited too.
"""

import hashlib
import logging
import time
from dataclasses import dataclass, field

from langgraph.types import Command

from app.access import Principal
from app.agent.graph import AgentDeps, build_graph
from app.security.audit import AuditEntry, write_audit

log = logging.getLogger(__name__)


class ThreadExists(Exception):
    """ask() was called with a thread_id that already has state."""


class NoPendingApproval(Exception):
    """resume() was called on a thread that is not waiting for approval."""


@dataclass
class AgentResult:
    thread_id: str
    status: str  # "answered" or "pending_approval"
    answer: dict | None
    pending_action: dict | None
    intent: str | None
    tool_calls: list[dict] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    prompt_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> str:
        if self.status == "pending_approval":
            return "pending_approval"
        return "refused" if self.answer and self.answer.get("refused") else "answered"


class Agent:
    def __init__(self, deps: AgentDeps, checkpointer) -> None:
        self._deps = deps
        self._graph = build_graph(deps, checkpointer)

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _result(self, thread_id: str) -> AgentResult:
        snapshot = self._graph.get_state(self._config(thread_id))
        values = snapshot.values
        pending = bool(snapshot.interrupts)
        chunks = values.get("chunks", [])
        return AgentResult(
            thread_id=thread_id,
            status="pending_approval" if pending else "answered",
            answer=None if pending else values.get("answer"),
            pending_action=values.get("pending_action") if pending else None,
            intent=values.get("intent"),
            tool_calls=values.get("tool_calls", []),
            chunk_ids=[c["chunk_id"] for c in chunks],
            doc_ids=[c["doc_id"] for c in chunks],
            prompt_ids=values.get("prompt_ids", []),
            errors=values.get("errors", []),
        )

    def _audit(self, entry: AuditEntry, result: AgentResult | None) -> None:
        if result is not None:
            entry.intent = result.intent
            entry.prompt_ids = result.prompt_ids
            entry.retrieved_doc_ids = result.doc_ids
            entry.retrieved_chunk_ids = result.chunk_ids
            entry.tool_calls = result.tool_calls
            if result.answer:
                entry.answer = result.answer.get("answer")
            if result.errors and not entry.error:
                entry.error = "; ".join(result.errors)
        entry.provider, entry.model = self._deps.provider.name, self._deps.provider.model
        write_audit(self._deps.conn, entry)

    def ask(self, thread_id: str, question: str, principal: Principal) -> AgentResult:
        config = self._config(thread_id)
        if self._graph.get_state(config).values:
            raise ThreadExists(thread_id)
        start, result, error = time.perf_counter(), None, None
        log.info("ask thread=%s user=%s question=%r", thread_id, principal.user_id, question)
        try:
            self._graph.invoke(
                {
                    "question": question,
                    "principal": {
                        "user_id": principal.user_id,
                        "tenant_id": principal.tenant_id,
                        "clearance": principal.clearance,
                    },
                    "tool_calls": [],
                    "prompt_ids": [],
                    "errors": [],
                },
                config,
            )
            result = self._result(thread_id)
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._audit(
                AuditEntry(
                    event="ask",
                    thread_id=thread_id,
                    principal=principal,
                    outcome=result.outcome if result else "error",
                    latency_ms=(time.perf_counter() - start) * 1000,
                    question=question,
                    error=error,
                ),
                result,
            )

    def resume(self, thread_id: str, *, approved: bool, approver: Principal) -> AgentResult:
        """Continue a paused thread with the reviewer's decision. Which principals may approve
        is decided by the API layer (milestone 7); here the approver is recorded."""
        config = self._config(thread_id)
        if not self._graph.get_state(config).interrupts:
            raise NoPendingApproval(thread_id)
        # Deterministic idempotency key for this approval: retrying the same resume can never
        # apply the reschedule twice (see shipment_reschedules.action_id).
        action_id = hashlib.sha256(f"{thread_id}:reschedule".encode()).hexdigest()[:32]
        start, result, error = time.perf_counter(), None, None
        log.info(
            "approval thread=%s approver=%s approved=%s", thread_id, approver.user_id, approved
        )
        try:
            self._graph.invoke(
                Command(
                    resume={
                        "approved": approved,
                        "approver": approver.user_id,
                        "action_id": action_id,
                    }
                ),
                config,
            )
            result = self._result(thread_id)
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._audit(
                AuditEntry(
                    event="approval",
                    thread_id=thread_id,
                    principal=approver,
                    outcome=("approved" if approved else "rejected") if result else "error",
                    latency_ms=(time.perf_counter() - start) * 1000,
                    error=error,
                ),
                result,
            )
