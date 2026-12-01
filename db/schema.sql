-- Application schema. Safe to run repeatedly: `uv run python -m app.db init`.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per corpus file, copied from corpus/manifest.json.
CREATE TABLE IF NOT EXISTS documents (
    doc_id             text PRIMARY KEY,
    title              text NOT NULL,
    source_path        text NOT NULL,
    tenant_id          text NOT NULL,
    access_level       text NOT NULL CHECK (access_level IN ('public', 'customer', 'internal')),
    contains_injection boolean NOT NULL DEFAULT false,
    updated_at         timestamptz NOT NULL DEFAULT now()
);

-- One row per chunk, per strategy. Both strategies live side by side, so the eval can switch
-- between them with `WHERE strategy = ...` instead of re-ingesting.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     text PRIMARY KEY,            -- '<doc_id>:<strategy>:<ordinal>'
    doc_id       text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    strategy     text NOT NULL CHECK (strategy IN ('fixed', 'heading')),
    ordinal      integer NOT NULL,
    heading      text,
    content      text NOT NULL,
    -- Copied from `documents` so retrieval can filter and rank without a join.
    -- Kept in sync because they are part of the ingestion fingerprint (see app/ingest.py).
    title        text NOT NULL,
    tenant_id    text NOT NULL,
    access_level text NOT NULL,
    embedding    vector(768) NOT NULL,
    -- Computed by Postgres on every insert or update; never written by the app.
    -- Same text the embedding sees (title + heading + content), with weights so that a match
    -- in the title (A) counts more than one in the heading (B) or body (D) in ts_rank_cd.
    tsv          tsvector GENERATED ALWAYS AS (
                     setweight(to_tsvector('english', title), 'A')
                     || setweight(to_tsvector('english', coalesce(heading, '')), 'B')
                     || setweight(to_tsvector('english', content), 'D')
                 ) STORED,
    UNIQUE (doc_id, strategy, ordinal)
);

-- What was last ingested for each (document, strategy). If the fingerprint matches,
-- re-ingesting that document is skipped.
CREATE TABLE IF NOT EXISTS chunk_sets (
    doc_id      text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    strategy    text NOT NULL,
    fingerprint text NOT NULL,
    chunk_count integer NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (doc_id, strategy)
);

-- ---------- search indexes ----------

-- HNSW: a layered graph of nearest neighbours, searched greedily from a coarse top layer
-- down to the full bottom layer. Approximate (it can miss a true neighbour), but fast, and
-- unlike IVFFlat it needs no training step, so it can be created on an empty table.
-- vector_cosine_ops matches the <=> (cosine distance) operator used in queries.
-- Defaults: m = 16 links per node, ef_construction = 64.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- GIN: an inverted index, lexeme -> list of rows that contain it. Makes `tsv @@ query` fast.
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

-- Every query filters on strategy plus the access columns.
CREATE INDEX IF NOT EXISTS chunks_scope_idx ON chunks (strategy, tenant_id, access_level);

-- ---------- LLM usage ----------

-- One row per model call, including failed calls that were still billed. Feeds the monthly
-- spend cap (app/llm/metering.py) and the cost numbers in eval reports.
CREATE TABLE IF NOT EXISTS llm_usage (
    id            bigserial PRIMARY KEY,
    created_at    timestamptz NOT NULL DEFAULT now(),
    provider      text NOT NULL,
    model         text NOT NULL,
    prompt_id     text,
    input_tokens  integer NOT NULL,
    output_tokens integer NOT NULL,
    cost_usd      numeric(12, 6) NOT NULL,
    latency_ms    real NOT NULL,
    outcome       text NOT NULL
);
CREATE INDEX IF NOT EXISTS llm_usage_created_at_idx ON llm_usage (created_at);

-- ---------- fake shipments (agent tools) ----------

-- SYNTHETIC: fictional shipments for the agent's tools; seeded by app/shipments.py.
CREATE TABLE IF NOT EXISTS shipments (
    tracking_id      text PRIMARY KEY CHECK (tracking_id ~ '^KF[0-9]{9}$'),
    tenant_id        text NOT NULL,
    service          text NOT NULL CHECK (service IN ('express', 'standard', 'economy', 'coldchain')),
    status           text NOT NULL CHECK (status IN ('label_created', 'in_transit', 'out_for_delivery',
                         'delivered', 'held_at_customs', 'at_service_point', 'returned_to_sender')),
    is_cod           boolean NOT NULL DEFAULT false,
    scheduled_date   date NOT NULL,
    reschedule_count integer NOT NULL DEFAULT 0,
    last_event       text NOT NULL,
    recipient_name   text NOT NULL,   -- personal data: never sent to the model (see app/tools.py)
    recipient_phone  text NOT NULL,
    updated_at       timestamptz NOT NULL DEFAULT now()
);

-- One row per approved reschedule. action_id is the idempotency key: if the execute step
-- runs twice for the same approval (crash and retry), the second insert does nothing and the
-- shipment is not moved twice.
CREATE TABLE IF NOT EXISTS shipment_reschedules (
    action_id   text PRIMARY KEY,
    tracking_id text NOT NULL REFERENCES shipments (tracking_id),
    old_date    date NOT NULL,
    new_date    date NOT NULL,
    approved_by text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- ---------- audit log ----------

-- One row per request: every ask and every approval decision, including failed ones.
-- Free text (question, answer, tool results) is stored masked (app/security/masking.py).
CREATE TABLE IF NOT EXISTS audit_log (
    id                  bigserial PRIMARY KEY,
    created_at          timestamptz NOT NULL DEFAULT now(),
    event               text NOT NULL CHECK (event IN ('ask', 'approval')),
    thread_id           text NOT NULL,
    user_id             text NOT NULL,
    tenant_id           text NOT NULL,
    clearance           text NOT NULL,
    question            text,
    intent              text,
    prompt_ids          text[] NOT NULL DEFAULT '{}',
    provider            text,
    model               text,
    retrieved_doc_ids   text[] NOT NULL DEFAULT '{}',
    retrieved_chunk_ids text[] NOT NULL DEFAULT '{}',
    tool_calls          jsonb NOT NULL DEFAULT '[]',
    outcome             text NOT NULL CHECK (outcome IN
                            ('answered', 'refused', 'pending_approval', 'approved', 'rejected', 'error')),
    answer              text,
    error               text,
    latency_ms          real NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_log_thread_idx ON audit_log (thread_id);
CREATE INDEX IF NOT EXISTS audit_log_user_idx ON audit_log (tenant_id, user_id, created_at);

-- Append-only: an audit trail that can be edited proves nothing. A role with table-owner or
-- superuser rights could still drop the trigger; in production the app would connect as a
-- role that has only INSERT and SELECT on this table.
CREATE OR REPLACE FUNCTION audit_log_reject_change() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS audit_log_append_only ON audit_log;
CREATE TRIGGER audit_log_append_only BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_reject_change();
