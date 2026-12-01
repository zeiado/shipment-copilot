"""Write one audit row per request: who asked, which prompt versions, which documents were
retrieved, which tools ran, and the outcome. Free text is masked before it is stored."""

import json
from dataclasses import dataclass, field

import psycopg

from app.access import Principal
from app.security.masking import mask_data, mask_text


@dataclass
class AuditEntry:
    event: str  # "ask" or "approval"
    thread_id: str
    principal: Principal
    outcome: str  # answered | refused | pending_approval | approved | rejected | error
    latency_ms: float
    question: str | None = None
    intent: str | None = None
    prompt_ids: list[str] = field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    retrieved_doc_ids: list[str] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    answer: str | None = None
    error: str | None = None


def write_audit(conn: psycopg.Connection, e: AuditEntry) -> None:
    conn.execute(
        """
        INSERT INTO audit_log (event, thread_id, user_id, tenant_id, clearance, question,
            intent, prompt_ids, provider, model, retrieved_doc_ids, retrieved_chunk_ids,
            tool_calls, outcome, answer, error, latency_ms)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)
        """,
        (
            e.event,
            e.thread_id,
            e.principal.user_id,
            e.principal.tenant_id,
            e.principal.clearance,
            mask_text(e.question) if e.question else None,
            e.intent,
            # dict.fromkeys keeps order and removes duplicates (resume repeats prompt IDs)
            list(dict.fromkeys(e.prompt_ids)),
            e.provider,
            e.model,
            list(dict.fromkeys(e.retrieved_doc_ids)),
            e.retrieved_chunk_ids,
            json.dumps(mask_data(e.tool_calls), default=str),
            e.outcome,
            mask_text(e.answer) if e.answer else None,
            mask_text(e.error) if e.error else None,
            e.latency_ms,
        ),
    )
