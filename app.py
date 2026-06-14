"""
TSU Research Assistant — Streamlit chat UI.
Run:  streamlit run app.py
"""
import streamlit as st
import psycopg

from config import DB_DSN, LLM_MODEL
from rag import ask

st.set_page_config(page_title="TSU Campus Chatbot", page_icon="🐯", layout="wide")

st.title("🐯 TSU Campus Chatbot")
st.caption(f"Ask about admissions, programs, financial aid & campus life · model: {LLM_MODEL} · 100% free & open source · Unofficial student project")

# Sidebar: corpus stats
with st.sidebar:
    st.header("Corpus")
    try:
        with psycopg.connect(DB_DSN) as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM pages")
            n_papers = cur.fetchone()[0]
            cur.execute("SELECT count(*), count(embedding) FROM chunks")
            n_chunks, n_embedded = cur.fetchone()
        st.metric("Pages", n_papers)
        st.metric("Chunks", f"{n_embedded}/{n_chunks} embedded")
    except Exception as e:
        st.error(f"DB not reachable: {e}")
    st.divider()
    st.markdown("**Pipeline**: bge-m3 → pgvector + FTS → RRF → bge-reranker → Ollama")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask me anything about TSU..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving + generating (local models, first answer is slow)..."):
            try:
                result = ask(question)
            except Exception as e:
                # Final safety net: the UI must never show a raw traceback.
                result = {"answer": "Something went wrong handling that question. "
                          "Please check that Docker and Ollama are running, then try again.",
                          "sources": [], "latency_ms": 0, "status": "ui_error"}

        status = result.get("status", "ok")
        # Product thinking (skill #7): set expectations per outcome.
        if status == "generation_failed":
            st.warning("The local model couldn't finish in time, so here are the "
                       "most relevant pages instead.")
        elif status == "retrieval_failed":
            st.error("Search is temporarily unavailable (is Docker running?).")
        elif status == "no_results":
            st.info("No matching pages in the indexed content.")

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander(f"Sources ({len(result['sources'])}) · {result['latency_ms']} ms · {status}"):
                for i, s in enumerate(result["sources"], 1):
                    st.markdown(
                        f"**[{i}] [{s['title']}]({s['url']})** — *{s['section']}* "
                        f"(rerank {s.get('rerank_score', 0):.2f})\n\n> {s['content'][:300]}..."
                    )
    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
