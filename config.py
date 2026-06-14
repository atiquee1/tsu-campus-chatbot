"""Central config for the TSU Research Assistant — all free/open-source components."""
import os

# ── Database ─────────────────────────────────────────────────────
DB_DSN = os.getenv("TSU_CHATBOT_DB", "postgresql://postgres:postgres@localhost:5432/tsu_chatbot")

# ── Embeddings (local, sentence-transformers) ────────────────────
EMBED_MODEL = "BAAI/bge-m3"          # 1024-dim, strong multilingual retrieval
EMBED_DIM = 1024
EMBED_BATCH = 16                      # lower if RAM-constrained

# ── Reranker (local, CPU-capable) ────────────────────────────────
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# ── Generation (Ollama, local) ───────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("TSU_RAG_LLM", "qwen2.5:7b")   # 7b is much faster on CPU; set env var to override

# ── Chunking ─────────────────────────────────────────────────────
CHUNK_TOKENS = 500
CHUNK_OVERLAP = 50

# ── Retrieval ────────────────────────────────────────────────────
DENSE_TOP_K = 25      # candidates from vector search
SPARSE_TOP_K = 25     # candidates from full-text search
RRF_K = 60            # reciprocal rank fusion constant
FINAL_TOP_K = 5       # chunks passed to the LLM after reranking

PAPERS_DIR = os.getenv("TSU_RAG_PAPERS", "data/papers")
