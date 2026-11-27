-- =============================================================================
-- Customer Support Analytics Schema
-- PostgreSQL 16 + pgvector
-- =============================================================================

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------------
-- ENUM types
-- ---------------------------------------------------------------------------
DO $$ BEGIN
    CREATE TYPE ticket_status AS ENUM (
        'open', 'in_progress', 'waiting_customer', 'resolved', 'closed'
    );
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE ticket_priority AS ENUM ('low', 'medium', 'high', 'critical');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE ticket_category AS ENUM (
        'billing', 'technical', 'shipping', 'returns', 'account', 'general'
    );
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

-- ---------------------------------------------------------------------------
-- support_tickets
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS support_tickets (
    id               SERIAL PRIMARY KEY,
    ticket_id        VARCHAR(20)      NOT NULL UNIQUE,
    customer_id      VARCHAR(20)      NOT NULL,
    customer_name    VARCHAR(120)     NOT NULL,
    customer_email   VARCHAR(254)     NOT NULL,
    category         ticket_category  NOT NULL,
    priority         ticket_priority  NOT NULL DEFAULT 'medium',
    status           ticket_status    NOT NULL DEFAULT 'open',
    subject          TEXT             NOT NULL,
    description      TEXT             NOT NULL,
    agent_id         VARCHAR(20),
    agent_name       VARCHAR(120),
    created_at       TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    resolved_at      TIMESTAMPTZ,
    first_response_at TIMESTAMPTZ,
    resolution_time_hours NUMERIC(10, 2),  -- computed at resolve time
    csat_score       SMALLINT CHECK (csat_score BETWEEN 1 AND 5),
    tags             TEXT[]           DEFAULT '{}'
);

-- SLA targets in hours by priority
CREATE TABLE IF NOT EXISTS sla_targets (
    priority          ticket_priority PRIMARY KEY,
    response_hours    NUMERIC(5, 2) NOT NULL,
    resolution_hours  NUMERIC(5, 2) NOT NULL
);

INSERT INTO sla_targets (priority, response_hours, resolution_hours) VALUES
    ('low',      24,  168),
    ('medium',    8,   72),
    ('high',      4,   24),
    ('critical',  1,    8)
ON CONFLICT (priority) DO NOTHING;

-- ---------------------------------------------------------------------------
-- policy_chunks (RAG knowledge base)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS policy_chunks (
    id           SERIAL PRIMARY KEY,
    source       VARCHAR(255)  NOT NULL,  -- file name / URL
    doc_type     VARCHAR(50)   NOT NULL DEFAULT 'policy',  -- 'faq' | 'policy' | 'guide'
    title        TEXT,
    chunk_index  INTEGER       NOT NULL,
    content      TEXT          NOT NULL,
    token_count  INTEGER,
    embedding    vector(768),             -- text-embedding-004 dimension
    created_at   TIMESTAMPTZ   NOT NULL DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- Indexes
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_tickets_category    ON support_tickets (category);
CREATE INDEX IF NOT EXISTS idx_tickets_status      ON support_tickets (status);
CREATE INDEX IF NOT EXISTS idx_tickets_priority    ON support_tickets (priority);
CREATE INDEX IF NOT EXISTS idx_tickets_created_at  ON support_tickets (created_at);
CREATE INDEX IF NOT EXISTS idx_tickets_resolved_at ON support_tickets (resolved_at);
CREATE INDEX IF NOT EXISTS idx_tickets_customer_id ON support_tickets (customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_agent_id    ON support_tickets (agent_id);

CREATE INDEX IF NOT EXISTS idx_chunks_source  ON policy_chunks (source);
CREATE INDEX IF NOT EXISTS idx_chunks_doctype ON policy_chunks (doc_type);

-- HNSW index for fast approximate nearest-neighbour search (cosine distance)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON policy_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ---------------------------------------------------------------------------
-- Helper: auto-update updated_at
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_tickets_updated_at ON support_tickets;
CREATE TRIGGER trg_tickets_updated_at
    BEFORE UPDATE ON support_tickets
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
