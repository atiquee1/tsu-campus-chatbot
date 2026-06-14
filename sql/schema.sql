-- TSU Campus Chatbot: RAG schema (web-content edition)
-- Requires: PostgreSQL 15+ with pgvector extension
-- Run: psql -d tsu_chatbot -f sql/schema.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- ── Pages (one row per crawled URL) ──────────────────────────────
CREATE TABLE IF NOT EXISTS pages (
    id           BIGSERIAL PRIMARY KEY,
    url          TEXT UNIQUE NOT NULL,
    title        TEXT,
    section      TEXT,             -- 'admissions', 'financial-aid', 'academics', ...
    content_hash TEXT,             -- detect changed pages on re-crawl
    crawled_at   TIMESTAMPTZ DEFAULT now()
);

-- ── Chunks ───────────────────────────────────────────────────────
-- bge-m3 produces 1024-dim embeddings
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    page_id     BIGINT REFERENCES pages(id) ON DELETE CASCADE,
    content     TEXT NOT NULL,
    token_count INT,
    embedding   vector(1024),
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(page_id);

-- ── Query log (monitoring from day one) ──────────────────────────
CREATE TABLE IF NOT EXISTS query_log (
    id              BIGSERIAL PRIMARY KEY,
    question        TEXT NOT NULL,
    answer          TEXT,
    retrieved_ids   BIGINT[],
    latency_ms      INT,
    model           TEXT,
    user_feedback   SMALLINT,
    created_at      TIMESTAMPTZ DEFAULT now()
);
