"""
Full RAG pipeline: hybrid retrieval → grounded generation with Ollama (local LLM).

Reliability engineering (transcript skill #4):
  - generous timeout sized for CPU inference
  - retry with exponential backoff on transient failures
  - graceful fallback: on generation failure, return retrieved sources
    instead of crashing, with a clear status the UI can render
  - structured status field ('ok' | 'no_results' | 'generation_failed')
    so the caller never sees a raw traceback

Observability (transcript skill #6): every query is logged to query_log,
including the failure status, so failures are measurable, not invisible.
"""
import time

import psycopg
import requests

from config import DB_DSN, OLLAMA_URL, LLM_MODEL
from search import hybrid_search

# ── Reliability knobs ────────────────────────────────────────────
GEN_TIMEOUT = 900       # seconds; CPU inference of larger models is slow
GEN_RETRIES = 2         # additional attempts after the first
BACKOFF_BASE = 2.0      # seconds; doubles each retry (2s, 4s, ...)

SYSTEM_PROMPT = """You are the official-style TSU Campus Assistant, answering questions \
about Tennessee State University using crawled pages from www.tnstate.edu.

Rules:
1. Answer ONLY from the provided context chunks.
2. Cite sources inline as [1], [2], ... matching the numbered chunks.
3. If the context does not contain the answer, say exactly: \
"I could not find this on the TSU website pages I have indexed." Then suggest \
which TSU office to contact (admissions, registrar, financial aid, etc.) if obvious.
4. Be friendly, clear, and concise. Include URLs, deadlines, phone numbers, and \
office names when present in the context.
5. Never invent dates, deadlines, fees, or contact information."""


def build_context(chunks):
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[{i}] {c['title']} — {c['url']}\n{c['content']}")
    return "\n\n---\n\n".join(blocks)


def ollama_healthy() -> bool:
    """Quick pre-flight check so we fail fast with a clear message
    instead of hanging when Ollama isn't running."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def generate(question: str, chunks) -> str:
    """Call Ollama with retry + exponential backoff.

    Raises the last exception if all attempts fail; the caller (ask)
    is responsible for turning that into a graceful fallback."""
    prompt = (f"Context chunks:\n\n{build_context(chunks)}\n\n"
              f"Question: {question}\n\nAnswer (with [n] citations):")
    payload = {"model": LLM_MODEL, "system": SYSTEM_PROMPT,
               "prompt": prompt, "stream": False,
               "options": {"temperature": 0.2, "num_ctx": 8192}}

    last_err = None
    for attempt in range(GEN_RETRIES + 1):
        try:
            resp = requests.post(f"{OLLAMA_URL}/api/generate",
                                 json=payload, timeout=GEN_TIMEOUT)
            resp.raise_for_status()
            return resp.json()["response"].strip()
        except requests.RequestException as e:
            last_err = e
            if attempt < GEN_RETRIES:
                wait = BACKOFF_BASE * (2 ** attempt)
                print(f"  [retry] generation attempt {attempt + 1} failed "
                      f"({type(e).__name__}); retrying in {wait:.0f}s")
                time.sleep(wait)
    raise last_err


def fallback_answer(chunks) -> str:
    """Graceful degradation: if the model can't generate, still give the
    user the most relevant pages we retrieved, with links."""
    lines = ["I found relevant TSU pages but couldn't generate a written "
             "answer just now (the local model timed out). Here are the most "
             "relevant pages — they likely contain what you need:\n"]
    for i, c in enumerate(chunks[:3], start=1):
        lines.append(f"{i}. {c['title']}\n   {c['url']}")
    lines.append("\nTip: a smaller/faster model (e.g. qwen2.5:7b) usually "
                 "fixes timeouts on CPU-only machines.")
    return "\n".join(lines)


def log_query(question, answer, chunk_ids, latency_ms, status):
    """Observability: record every query including its status.
    Best-effort — a logging failure must never break the user's answer."""
    try:
        with psycopg.connect(DB_DSN) as conn, conn.cursor() as cur:
            cur.execute(
                """INSERT INTO query_log
                   (question, answer, retrieved_ids, latency_ms, model)
                   VALUES (%s, %s, %s, %s, %s)""",
                (question, f"[{status}] {answer}", chunk_ids, latency_ms, LLM_MODEL),
            )
            conn.commit()
    except Exception as e:
        print(f"  [warn] query_log write failed: {e}")


def ask(question: str):
    """Main entry point. Always returns a dict with a 'status' field;
    never raises to the caller. status in {ok, no_results, generation_failed,
    retrieval_failed}."""
    t0 = time.time()

    # Retrieval (its own try so a DB/search hiccup is handled, not crashed)
    try:
        chunks = hybrid_search(question)
    except Exception as e:
        latency = int((time.time() - t0) * 1000)
        msg = ("Search is temporarily unavailable. Please confirm the database "
               "(Docker) is running, then try again.")
        log_query(question, f"retrieval error: {e}", [], latency, "retrieval_failed")
        return {"answer": msg, "sources": [], "latency_ms": latency,
                "status": "retrieval_failed"}

    if not chunks:
        latency = int((time.time() - t0) * 1000)
        answer = "I could not find this on the TSU website pages I have indexed."
        log_query(question, answer, [], latency, "no_results")
        return {"answer": answer, "sources": [], "latency_ms": latency,
                "status": "no_results"}

    # Generation with graceful fallback
    if not ollama_healthy():
        latency = int((time.time() - t0) * 1000)
        answer = fallback_answer(chunks)
        log_query(question, "ollama unreachable", [c["id"] for c in chunks],
                  latency, "generation_failed")
        return {"answer": answer, "sources": chunks, "latency_ms": latency,
                "status": "generation_failed"}

    try:
        answer = generate(question, chunks)
        status = "ok"
    except requests.RequestException:
        answer = fallback_answer(chunks)
        status = "generation_failed"

    latency = int((time.time() - t0) * 1000)
    log_query(question, answer, [c["id"] for c in chunks], latency, status)
    return {"answer": answer, "sources": chunks, "latency_ms": latency, "status": status}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What are the admission requirements for freshmen?"
    result = ask(q)
    print(f"[status: {result['status']}]\n")
    print(result["answer"])
    print(f"\n--- {result['latency_ms']} ms, {len(result['sources'])} sources ---")
    for i, s in enumerate(result["sources"], 1):
        print(f"[{i}] {s['title']} — {s['url']}")
