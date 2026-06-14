"""
Hybrid retrieval: dense (pgvector) + sparse (Postgres FTS) → RRF fusion → bge reranker.
All components free and local.
"""
from functools import lru_cache

import psycopg
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import (DB_DSN, EMBED_MODEL, RERANK_MODEL,
                    DENSE_TOP_K, SPARSE_TOP_K, RRF_K, FINAL_TOP_K)


@lru_cache(maxsize=1)
def embedder():
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def reranker():
    return CrossEncoder(RERANK_MODEL)


def dense_search(cur, qvec, k=DENSE_TOP_K):
    cur.execute(
        """SELECT id FROM chunks
           WHERE embedding IS NOT NULL
           ORDER BY embedding <=> %s::vector
           LIMIT %s""",
        (qvec, k),
    )
    return [r[0] for r in cur.fetchall()]


def sparse_search(cur, query, k=SPARSE_TOP_K):
    cur.execute(
        """SELECT id FROM chunks
           WHERE tsv @@ plainto_tsquery('english', %s)
           ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC
           LIMIT %s""",
        (query, query, k),
    )
    return [r[0] for r in cur.fetchall()]


def rrf_fuse(*ranked_lists, k=RRF_K):
    """Reciprocal Rank Fusion: score = Σ 1/(k + rank)."""
    scores = {}
    for lst in ranked_lists:
        for rank, cid in enumerate(lst, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def fetch_chunks(cur, ids):
    if not ids:
        return []
    cur.execute(
        """SELECT c.id, c.content, p.section, p.url, p.title
           FROM chunks c JOIN pages p ON p.id = c.page_id
           WHERE c.id = ANY(%s)""",
        (ids,),
    )
    by_id = {r[0]: {"id": r[0], "content": r[1], "section": r[2],
                    "url": r[3], "title": r[4]} for r in cur.fetchall()}
    return [by_id[i] for i in ids if i in by_id]


def hybrid_search(question: str, top_k: int = FINAL_TOP_K):
    qvec = embedder().encode(question, normalize_embeddings=True).tolist()
    with psycopg.connect(DB_DSN) as conn, conn.cursor() as cur:
        fused = rrf_fuse(dense_search(cur, qvec), sparse_search(cur, question))
        candidates = fetch_chunks(cur, fused[:DENSE_TOP_K])
    if not candidates:
        return []
    # Rerank with cross-encoder
    pairs = [(question, c["content"]) for c in candidates]
    scores = reranker().predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[:top_k]


if __name__ == "__main__":
    import sys, json
    q = " ".join(sys.argv[1:]) or "How do I apply for financial aid?"
    for c in hybrid_search(q):
        print(f"[{c['rerank_score']:.3f}] {c['title']} ({c['url']})")
        print("   ", c["content"][:160], "...\n")
