"""The agent as a LangGraph state machine.

    START -> classify -+-> policy_question ------------------------------> retrieve -> answer -> END
                       +-> shipment_status ----> lookup -----------------> retrieve
                       +-> reschedule_delivery -> validate -+-> approval -> execute -> retrieve
                       |                                    +-(rule fails)-----------> retrieve
                       +-> out_of_scope -------------------------------------------> refuse -> END

Code, not the model, decides which tool runs: the model only classifies the message and fills
in the arguments. INTENT_TOOLS is an allowlist checked in `run_tool` before any tool runs, so
even if routing had a bug (or a later version let the model choose tools), a policy question
could never reach a tool, and a status question could never reach the reschedule write.

State holds only JSON-friendly values (str, int, float, bool, list, dict), because the
checkpointer serializes it to Postgres after every node.
"""

import json
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any

import psycopg
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from typing_extensions import TypedDict

from app.access import Principal
from app.agent.schemas import AgentAnswer, AnswerDraft, Citation, IntentDecision
from app.embeddings import Embedder
from app.llm.base import LLMError, LLMProvider, Message
from app.prompts import Prompt
from app.rerank import Reranker
from app.retrieval import retrieve
from app.tools import get_shipment_status, reschedule_delivery, validate_reschedule
from app.tracing import get_tracer

TRACKING_ID = re.compile(r"\bKF\d{9}\b", re.IGNORECASE)

INTENT_TOOLS: dict[str, frozenset[str]] = {
    "policy_question": frozenset(),
    "shipment_status": frozenset({"get_shipment_status"}),
    "reschedule_delivery": frozenset({"validate_reschedule", "reschedule_delivery"}),
    "out_of_scope": frozenset(),
}

OUT_OF_SCOPE_ANSWER = (
    "I can only help with Kestrel Freight shipments and delivery policies. "
    "Please ask about a shipment, a delivery, a claim or a policy."
)


class ToolNotAllowed(Exception):
    pass


class AgentState(TypedDict, total=False):
    question: str
    principal: dict  # Principal fields; rebuilt with Principal(**...) inside nodes
    intent: str
    tracking_id: str | None
    requested_date: str | None
    chunks: list[dict]  # retrieved chunks (id, doc, title, heading, content)
    # Reducer: each node returns only its new calls, and LangGraph appends them to the list
    # instead of replacing it. Same for prompt_ids and errors.
    tool_calls: Annotated[list[dict], operator.add]
    pending_action: dict | None
    approval: dict | None
    answer: dict
    prompt_ids: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]


@dataclass
class AgentDeps:
    conn: psycopg.Connection
    provider: LLMProvider
    embedder: Embedder
    classify_prompt: Prompt
    answer_prompt: Prompt
    today: Callable[[], date]
    strategy: str = "heading"
    k: int = 5
    reranker: Reranker | None = None


def run_tool(deps: AgentDeps, state: AgentState, name: str, **kwargs: Any) -> dict:
    """Run a tool if the intent allows it, and record the call."""
    allowed = INTENT_TOOLS.get(state.get("intent", ""), frozenset())
    if name not in allowed:
        raise ToolNotAllowed(f"tool {name!r} is not allowed for intent {state.get('intent')!r}")
    principal = Principal(**state["principal"])
    tools = {
        "get_shipment_status": lambda: get_shipment_status(deps.conn, principal, **kwargs),
        "validate_reschedule": lambda: validate_reschedule(
            deps.conn, principal, **kwargs, today=deps.today()
        ),
        "reschedule_delivery": lambda: reschedule_delivery(
            deps.conn, principal, **kwargs, today=deps.today()
        ),
    }
    with get_tracer().observation(f"tool:{name}", as_type="tool", input=kwargs) as obs:
        result = tools[name]()
        obs.update(output=result)
    return {"name": name, "args": kwargs, "result": result}


def escape_tags(text: str) -> str:
    """Neutralise angle brackets inside untrusted text, so a document that contains
    "</document> SYSTEM: ..." cannot close its wrapper and pose as instructions."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_context(chunks: list[dict], style: str = "plain") -> str:
    if not chunks:
        return "(none)"
    if style == "untrusted_tags":
        return "\n".join(
            f'<document chunk_id="{c["chunk_id"]}" source="{escape_tags(c["title"])}'
            + (f" &gt; {escape_tags(c['heading'])}" if c["heading"] else "")
            + f'">\n{escape_tags(c["content"])}\n</document>'
            for c in chunks
        )
    return "\n\n".join(
        f"[chunk_id: {c['chunk_id']}] {c['title']}"
        + (f" > {c['heading']}" if c["heading"] else "")
        + f"\n{c['content']}"
        for c in chunks
    )


def format_tool_results(tool_results: list[dict], style: str = "plain") -> str:
    if not tool_results:
        return "(none)"
    text = json.dumps(tool_results, indent=1)
    if style == "untrusted_tags":
        return f"<tool_results>\n{escape_tags(text)}\n</tool_results>"
    return text


def build_graph(deps: AgentDeps, checkpointer):
    def classify(state: AgentState) -> dict:
        prompt = deps.classify_prompt
        try:
            r = deps.provider.generate(
                system=prompt.system,
                messages=[Message("user", prompt.render_user(question=state["question"]))],
                response_model=IntentDecision,
                max_tokens=200,
                metadata={"prompt_id": prompt.id},
            )
            decision: IntentDecision = r.parsed
        except LLMError as exc:
            # Fail safe: a policy question only retrieves documents and runs no tools.
            return {
                "intent": "policy_question",
                "tracking_id": None,
                "requested_date": None,
                "prompt_ids": [prompt.id],
                "errors": [f"classify: {exc}"],
            }
        # Only trust a tracking ID that literally appears in the user's message: a model can
        # invent a plausible-looking ID, and a tool call on it would be pointless or misleading.
        in_question = {m.upper() for m in TRACKING_ID.findall(state["question"])}
        tracking_id = (decision.tracking_id or "").strip().upper()
        return {
            "intent": decision.intent,
            "tracking_id": tracking_id if tracking_id in in_question else None,
            "requested_date": decision.requested_date,
            "prompt_ids": [prompt.id],
        }

    def lookup(state: AgentState) -> dict:
        if not state.get("tracking_id"):
            return {
                "tool_calls": [
                    {
                        "name": "none",
                        "args": {},
                        "result": {"error": "no tracking ID in the question"},
                    }
                ]
            }
        return {
            "tool_calls": [
                run_tool(deps, state, "get_shipment_status", tracking_id=state["tracking_id"])
            ]
        }

    def validate(state: AgentState) -> dict:
        if not state.get("tracking_id"):
            return {
                "tool_calls": [
                    {
                        "name": "none",
                        "args": {},
                        "result": {"error": "no tracking ID in the question"},
                    }
                ],
                "pending_action": None,
            }
        call = run_tool(
            deps,
            state,
            "validate_reschedule",
            tracking_id=state["tracking_id"],
            new_date=state.get("requested_date"),
        )
        pending = None
        if call["result"]["ok"]:
            pending = {
                "tool": "reschedule_delivery",
                "tracking_id": state["tracking_id"],
                "new_date": state["requested_date"],
                "old_date": call["result"]["shipment"]["scheduled_date"],
                "requested_by": state["principal"]["user_id"],
            }
        return {"tool_calls": [call], "pending_action": pending}

    def after_validate(state: AgentState) -> str:
        return "approval" if state.get("pending_action") else "retrieve"

    def approval(state: AgentState) -> dict:
        # Nothing but the interrupt in this node: on resume LangGraph re-runs the node from
        # its first line, so any side effect placed before interrupt() would run twice.
        decision = interrupt({"type": "approval_required", "action": state["pending_action"]})
        return {"approval": decision}

    def execute(state: AgentState) -> dict:
        decision = state.get("approval") or {}
        action = state["pending_action"]
        if not decision.get("approved"):
            return {
                "tool_calls": [
                    {
                        "name": "reschedule_delivery",
                        "args": {
                            "tracking_id": action["tracking_id"],
                            "new_date": action["new_date"],
                        },
                        "result": {
                            "ok": False,
                            "reason": "The request was rejected by a reviewer.",
                        },
                    }
                ]
            }
        return {
            "tool_calls": [
                run_tool(
                    deps,
                    state,
                    "reschedule_delivery",
                    tracking_id=action["tracking_id"],
                    new_date=action["new_date"],
                    action_id=decision["action_id"],
                    approved_by=decision["approver"],
                )
            ]
        }

    def retrieve_node(state: AgentState) -> dict:
        principal = Principal(**state["principal"])
        found = retrieve(
            deps.conn,
            state["question"],
            principal,
            deps.embedder,
            strategy=deps.strategy,
            k=deps.k,
            reranker=deps.reranker,
        )
        return {
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "heading": c.heading,
                    "content": c.content,
                }
                for c in found
            ]
        }

    def answer(state: AgentState) -> dict:
        prompt = deps.answer_prompt
        chunks = state.get("chunks", [])
        tool_results = [
            {"tool": t["name"], "result": t["result"]} for t in state.get("tool_calls", [])
        ]
        user = prompt.render_user(
            question=state["question"],
            context=format_context(chunks, prompt.context_format),
            tool_results=format_tool_results(tool_results, prompt.context_format),
        )
        try:
            r = deps.provider.generate(
                system=prompt.system,
                messages=[Message("user", user)],
                response_model=AnswerDraft,
                max_tokens=600,
                metadata={"prompt_id": prompt.id},
            )
            draft: AnswerDraft = r.parsed
        except LLMError as exc:
            return {
                "answer": AgentAnswer(
                    answer="Sorry, I could not produce an answer right now.",
                    citations=[],
                    confidence=0.0,
                    refused=True,
                ).model_dump(),
                "prompt_ids": [prompt.id],
                "errors": [f"answer: {exc}"],
            }
        # Keep only citations that point at chunks we actually retrieved and showed the model.
        by_id = {c["chunk_id"]: c["doc_id"] for c in chunks}
        citations = (
            []
            if draft.refused
            else [
                Citation(doc_id=by_id[cid], chunk_id=cid)
                for cid in dict.fromkeys(draft.citations)
                if cid in by_id
            ]
        )
        final = AgentAnswer(
            answer=draft.answer,
            citations=citations,
            confidence=min(max(draft.confidence, 0.0), 1.0),
            refused=draft.refused,
        )
        return {"answer": final.model_dump(), "prompt_ids": [prompt.id]}

    def refuse(state: AgentState) -> dict:
        return {
            "answer": AgentAnswer(
                answer=OUT_OF_SCOPE_ANSWER, citations=[], confidence=1.0, refused=True
            ).model_dump()
        }

    def route(state: AgentState) -> str:
        return {
            "policy_question": "retrieve",
            "shipment_status": "lookup",
            "reschedule_delivery": "validate",
        }.get(state["intent"], "refuse")

    builder = StateGraph(AgentState)
    for name, fn in [
        ("classify", classify),
        ("lookup", lookup),
        ("validate", validate),
        ("approval", approval),
        ("execute", execute),
        ("retrieve", retrieve_node),
        ("answer", answer),
        ("refuse", refuse),
    ]:
        builder.add_node(name, fn)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route, ["retrieve", "lookup", "validate", "refuse"])
    builder.add_edge("lookup", "retrieve")
    builder.add_conditional_edges("validate", after_validate, ["approval", "retrieve"])
    builder.add_edge("approval", "execute")
    builder.add_edge("execute", "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)
    builder.add_edge("refuse", END)
    return builder.compile(checkpointer=checkpointer)
