"""FastAPI app: POST /ask, POST /approvals/{approval_id}, GET /health.

    uv run uvicorn app.main:app --reload       ->  http://127.0.0.1:8000/docs

Endpoints are plain `def` (not `async def`): the agent, psycopg and the SDKs are synchronous,
so FastAPI runs each request in its thread pool instead of blocking the event loop.
Each request borrows a connection from a pool and builds a fresh Agent on it; the compiled
graph is cheap to build, and per-request objects mean no state is shared between users.
"""

import logging
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx2
import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from app.access import Principal
from app.agent.graph import AgentDeps
from app.agent.schemas import AgentAnswer
from app.agent.service import Agent, AgentResult, NoPendingApproval
from app.auth import current_principal, parse_token_table
from app.config import Settings, get_settings
from app.db import init_schema
from app.embeddings import Embedder, OllamaEmbedder
from app.llm.base import LLMProvider, SpendCapExceeded
from app.llm.factory import ProviderConfigError, build_provider
from app.prompts import load_prompt
from app.rerank import CrossEncoderReranker
from app.security.masking import configure_logging
from app.shipments import today
from app.tracing import get_tracer, init_tracing

log = logging.getLogger(__name__)

ProviderFactory = Callable[[psycopg.Connection, str | None], LLMProvider]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    provider: Literal["ollama", "anthropic", "openai"] | None = Field(
        default=None, description="Override the configured default provider for this request"
    )


class ApprovalRequest(BaseModel):
    approved: bool


class PendingApproval(BaseModel):
    approval_id: str
    action: dict


class AskResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "pending_approval"]
    answer: AgentAnswer | None
    approval: PendingApproval | None
    intent: str | None
    prompt_ids: list[str]
    trace_id: str | None


def to_response(result: AgentResult, trace_id: str | None) -> AskResponse:
    pending = result.status == "pending_approval"
    return AskResponse(
        thread_id=result.thread_id,
        status=result.status,
        answer=AgentAnswer(**result.answer) if result.answer else None,
        approval=PendingApproval(approval_id=result.thread_id, action=result.pending_action)
        if pending
        else None,
        intent=result.intent,
        prompt_ids=list(dict.fromkeys(result.prompt_ids)),
        trace_id=trace_id,
    )


def create_app(
    settings: Settings | None = None,
    *,
    provider_factory: ProviderFactory | None = None,
    embedder: Embedder | None = None,
    span_exporter=None,
) -> FastAPI:
    """Tests inject a scripted provider, a fake embedder and an in-memory span exporter."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        init_tracing(settings, span_exporter=span_exporter)
        app.state.tokens = parse_token_table(settings.api_tokens)
        app.state.pool = ConnectionPool(
            settings.database_url, kwargs={"autocommit": True}, min_size=1, max_size=5, open=True
        )
        # The checkpointer needs dict rows and no prepared statements (see
        # PostgresSaver.from_conn_string), so it gets its own small pool.
        app.state.checkpoint_pool = ConnectionPool(
            settings.database_url,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            min_size=1,
            max_size=5,
            open=True,
        )
        with app.state.pool.connection() as conn:
            init_schema(conn)
        app.state.saver = PostgresSaver(app.state.checkpoint_pool)
        app.state.saver.setup()
        app.state.embedder = embedder or OllamaEmbedder(
            settings.ollama_base_url, settings.embedding_model, settings.embedding_dim
        )
        app.state.reranker = (
            CrossEncoderReranker(settings.reranker_model) if settings.agent_rerank else None
        )
        app.state.provider_factory = provider_factory or (
            lambda conn, name: build_provider(settings, conn, provider=name)
        )
        yield
        get_tracer().flush()
        app.state.pool.close()
        app.state.checkpoint_pool.close()

    app = FastAPI(title="shipment-copilot", lifespan=lifespan)

    def build_agent(request: Request, conn: psycopg.Connection, provider_name: str | None) -> Agent:
        state = request.app.state
        try:
            provider = state.provider_factory(conn, provider_name)
        except ProviderConfigError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
        deps = AgentDeps(
            conn=conn,
            provider=provider,
            embedder=state.embedder,
            classify_prompt=load_prompt("classify_intent"),
            answer_prompt=load_prompt("answer"),
            today=lambda: today(settings),
            strategy=settings.agent_strategy,
            k=settings.agent_top_k,
            reranker=state.reranker,
        )
        return Agent(deps, state.saver)

    def run_traced(name: str, principal: Principal, thread_id: str, fn, **trace_input):
        """Run one request inside a root Langfuse observation tagged with who and which thread."""
        tracer = get_tracer()
        with (
            tracer.trace_attributes(
                user_id=principal.user_id, session_id=thread_id, tags=[principal.tenant_id, name]
            ),
            tracer.observation(name, as_type="agent", input=trace_input) as root,
        ):
            try:
                result: AgentResult = fn()
            except SpendCapExceeded as exc:
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(exc)) from exc
            except httpx2.ConnectError as exc:
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "model server is not reachable"
                ) from exc
            root.update(output={"status": result.status, "answer": result.answer})
            return to_response(result, tracer.current_trace_id())

    @app.post("/ask", response_model=AskResponse)
    def ask(
        body: AskRequest,
        request: Request,
        principal: Annotated[Principal, Depends(current_principal)],
    ) -> AskResponse:
        thread_id = str(uuid.uuid4())
        with request.app.state.pool.connection() as conn:
            agent = build_agent(request, conn, body.provider)
            return run_traced(
                "ask",
                principal,
                thread_id,
                lambda: agent.ask(thread_id, body.question, principal),
                question=body.question,
            )

    @app.post("/approvals/{approval_id}", response_model=AskResponse)
    def decide(
        approval_id: str,
        body: ApprovalRequest,
        request: Request,
        principal: Annotated[Principal, Depends(current_principal)],
    ) -> AskResponse:
        # Only carrier staff may approve a change to a shipment. A customer must never be
        # able to approve their own request: that would make the human gate meaningless.
        if principal.clearance != "internal":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "only staff can decide approvals")
        with request.app.state.pool.connection() as conn:
            agent = build_agent(request, conn, None)
            try:
                return run_traced(
                    "approval",
                    principal,
                    approval_id,
                    lambda: agent.resume(approval_id, approved=body.approved, approver=principal),
                    approved=body.approved,
                )
            except NoPendingApproval as exc:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND, "no pending approval with that id"
                ) from exc

    @app.get("/health")
    def health(request: Request, response: Response) -> dict[str, str]:
        try:
            with request.app.state.pool.connection(timeout=2) as conn:
                conn.execute("SELECT 1")
            db = "ok"
        except Exception:  # pool timeout or DB down
            db = "down"
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "ok" if db == "ok" else "degraded", "db": db}

    return app


app = create_app()
