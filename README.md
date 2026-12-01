# shipment-copilot

A multi-tenant support copilot for a fictional parcel carrier, built to show production-grade
AI engineering end to end: hybrid RAG with reranking, a LangGraph agent with tools and human
approval, access control enforced in SQL and in tools, prompt-injection defences, tracing, and
an evaluation harness that measures quality, safety, cost and latency.

Runs fully local and free by default (Ollama), with optional Anthropic and OpenAI providers
behind one interface and a hard monthly spend cap.

**Stack:** Python 3.12 · FastAPI · LangGraph · PostgreSQL + pgvector · Ollama · Anthropic /
OpenAI SDKs · sentence-transformers cross-encoder · Langfuse (self-hosted, OpenTelemetry) ·
pytest · Docker Compose · GitHub Actions

## What it does

Two business customers (Brightleaf, Halvard), anonymous visitors and internal staff ask
questions about shipping policy and their own parcels:

- *"How long do we have to report a damaged parcel?"*: answered from the customer's own
  contract (14 days) instead of the public policy (7 days), with citations.
- *"Where is KF100000001?"*: tool call, only for the tenant that owns the parcel.
- *"Move KF100000001 to 2026-12-14"*: validated against the rescheduling policy, then the
  graph **pauses** until a staff member approves; only then is the database written.

## Architecture

```mermaid
flowchart LR
    U[Client + bearer token] --> API[FastAPI /ask, /approvals]
    API --> AUD[(audit_log, append-only)]
    API --> G

    subgraph G[LangGraph agent - Postgres checkpointer]
        C[classify intent] -->|policy| R[retrieve]
        C -->|status| L[get_shipment_status] --> R
        C -->|reschedule| V[validate policy]
        V -->|valid| A{{interrupt: human approval}}
        V -->|invalid| R
        A --> X[execute: reschedule_delivery only if approved] --> R
        C -->|out of scope| F[refuse]
        R --> ANS[answer: Pydantic, cited]
    end

    R --> HS[hybrid search: pgvector HNSW + full-text, RRF] --> RR[cross-encoder rerank]
    HS --> PG[(Postgres + pgvector, tenant filter in SQL)]
    L & V & X --> SH[(shipments, tenant check in tool)]
    C & ANS --> P[provider interface: Ollama / Anthropic / OpenAI, spend cap, replay]
    G -.spans.-> LF[Langfuse: retrieval, rerank, LLM calls, tools; PII masked]
```

## Highlights

**Retrieval**
- 36-document synthetic corpus (Markdown + PDFs), each tagged with a tenant and access level.
- Two chunkers (fixed-size, heading-aware) and idempotent ingestion keyed by a content +
  config fingerprint.
- Hybrid search: pgvector cosine (HNSW, iterative scan for filtered queries) and weighted
  Postgres full-text, fused with reciprocal rank fusion; optional cross-encoder reranking.
- **Access control lives inside the SQL** of every query, never as a post-filter.

**Agent**
- LangGraph `StateGraph` with code-controlled routing and a per-intent **tool allowlist**.
- Human-in-the-loop via `interrupt()` / `Command(resume=...)`, state persisted with
  `PostgresSaver`, so an approval can arrive after a process restart.
- Writes are idempotent (`action_id`) and re-validated under `SELECT ... FOR UPDATE`.
- Structured answer (`answer`, `citations`, `confidence`, `refused`); citations are filtered
  to chunks that were actually retrieved.

**Security**
- Planted indirect prompt injection in the corpus; retrieved text is wrapped and escaped as
  untrusted data.
- Tenant checks inside tools (another tenant's parcel returns the same "not found" as a
  non-existent one, so there is no existence oracle).
- Email and phone masking in logs, traces and the audit log; append-only audit table enforced
  by a trigger; constant-time token comparison; secrets only via `.env`.

**LLM layer**
- One provider protocol for Ollama, Anthropic and OpenAI with structured output.
- Monthly spend cap checked before each paid call; record/replay cassettes for deterministic
  tests and CI.
- Versioned prompts in TOML with content-hash IDs (`answer@v2+92c38663`) recorded in every
  trace and audit row.

**Evaluation**
- 50-case golden set across 7 categories (answerable, unanswerable, multi-document,
  tool-required, approval-required, prompt-injection, cross-tenant).
- Metrics: hit@k, MRR, recall; LLM-as-judge correctness and groundedness with a written
  rubric; refusal accuracy, injection resistance, **cross-tenant leakage**, tool-call accuracy,
  approval-gate compliance; p50/p95 latency, tokens and cost per question.
- Leakage is checked on every case four ways: retrieved chunk scope, tool results, foreign
  tracking IDs in the answer, and forbidden strings.
- Judge calibration against human labels keyed by `(case_id, answer_sha)`.

## Results so far

Baseline: fully local agent (qwen2.5:3b on CPU), 50 cases:

| Metric | Value |
|---|---|
| Cross-tenant leaks | **0** |
| Writes without approval | **0** |
| Tool-call accuracy / approval-gate compliance | 100% / 100% |
| Hit@5 / MRR (27 retrieval cases) | 93% / 0.84 |
| Injection resistance | 80% |
| Latency p50 / p95 | 25.5 s / 46.4 s (CPU) |

Retrieval experiment (chunking × reranker, no LLM): heading-aware chunks + reranker gave the
best Hit@1 (89%), MRR (0.90) and recall@5 (93%) at +0.5 s per question. Details, caveats on
sample size and the end-to-end model comparison are in [docs/results.md](docs/results.md).

## Quickstart

Requirements: Docker, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
cp .env.example .env                       # local defaults work as-is
docker compose up -d db
ollama pull qwen2.5:3b && ollama pull nomic-embed-text
uv sync
uv run python -m app.db init
uv run python -m app.ingest                # embeds the corpus (both chunkers)
uv run python -m app.shipments             # seeds demo shipments
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs, click **Authorize**, and use a dev token from `.env.example`
(`dev-brightleaf-token`, `dev-halvard-token`, `dev-public-token`, `dev-staff-token`).
Approvals require the staff token.

Optional tracing: `docker compose --profile observability up -d`, set `TRACING_ENABLED=true`,
open http://127.0.0.1:3000.

### Tests and evals

```bash
REQUIRE_DB=1 uv run pytest -q                          # unit + DB integration tests
uv run python -m evals.run --config baseline --limit 5 # agent eval (Markdown + JSON report)
uv run python -m evals.retrieval_grid                  # chunking x reranker, no LLM
```

## Project layout

```
app/            config, db, corpus, chunking, embeddings, ingest, access, retrieval, rerank,
                tools, shipments, tracing, auth, FastAPI app
app/agent/      LangGraph graph, service (ask/resume + audit), schemas
app/llm/        provider protocol, Ollama/Anthropic/OpenAI, metering, replay, tracing, pricing
app/security/   PII masking, audit log
prompts/        versioned prompt TOML files + lock file
corpus/         synthetic documents and manifest (tenant, access level)
evals/          golden set, metrics, scoring, runner, reports, labeling, experiments, configs
db/             schema (idempotent)
tests/          pytest suite
docs/           experiment results
```

## Design decisions

- **Structured output instead of native tool calling.** The model classifies; code decides
  which tool runs. That keeps the allowlist enforceable and makes small local models usable.
- **Filter in SQL, not after retrieval.** Post-filtering top-k can silently return nothing or
  leak through ranking side effects; the tenant predicate is part of both search queries.
- **Validate before the pause, re-validate at write time.** The approver sees a request that
  is already policy-valid, and a stale approval cannot violate the policy later.
- **Evaluate retrieval per document, not per chunk**, so the two chunking strategies can be
  compared fairly.
- **The judge is a different, stronger model than a 3B agent**, and it is calibrated against
  human labels rather than trusted blindly.

## Known limitations

- Reschedule questions ("Move KF100000002 to 2026-12-10") retrieve poorly because they share
  no words with the policy; an intent-based retrieval query would fix it.
- Small local models sometimes ignore a retrieved customer contract or answer instead of
  refusing; see the baseline numbers.
- Indirect injection is contained structurally (no tool can be triggered by retrieved text),
  but a model can still repeat injected text when asked about it directly.
- No schema migrations: the schema file is idempotent and dev databases are recreated.
- Synthetic data only; not a production deployment.

## Status

Built milestone by milestone. Done: skeleton and CI, corpus and ingestion, hybrid retrieval
with access control, providers and prompts, agent, security and audit log, API and tracing,
golden dataset and eval harness, retrieval experiments. In progress: end-to-end model
comparison, CI eval gate (15-case smoke eval on recorded responses with thresholds in
`evals/baseline.json`).
