# TSU Campus Chatbot — Free & Open-Source RAG

A chatbot that answers questions about **Tennessee State University** (admissions,
academics, financial aid, housing, campus life) by crawling the public
**www.tnstate.edu** website. Same 100% free pipeline as the research assistant —
no API keys, no paid services, everything local.

> ⚠️ Unofficial student project. Always verify deadlines/fees with TSU offices.
> The crawler is polite: respects robots.txt, 1 request/second, identifies itself.

## Stack (all free / open source)

| Step | Tool |
|---|---|
| Crawling | requests + trafilatura (clean text extraction) |
| Database + vectors | PostgreSQL + pgvector |
| Embeddings | BAAI/bge-m3 (local) |
| Hybrid search | pgvector + Postgres FTS → RRF → bge-reranker-v2-m3 |
| LLM | Ollama (Qwen 2.5 14B or Llama 3.1 8B) |
| UI | Streamlit |
| Monitoring | query_log table in Postgres |

## Setup

```bash
# 1. Database
docker run -d --name tsu-chatbot-db \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=tsu_chatbot \
  -p 5432:5432 pgvector/pgvector:pg16
psql postgresql://postgres:postgres@localhost:5432/tsu_chatbot -f sql/schema.sql

# 2. Python
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 3. Local LLM
ollama pull qwen2.5:14b          # or llama3.1:8b for 8 GB RAM machines

# 4. Pipeline
python crawl.py --max 800        # sitemap-based crawl of tnstate.edu
python embed.py                  # local embeddings (one-time)
python rag.py "What are the freshman admission requirements?"
streamlit run app.py             # chat UI → http://localhost:8501
```

## How it differs from the research-paper version
- `crawl.py` replaces `ingest.py` — sitemap-first crawl with BFS fallback,
  content-hash change detection so re-crawls only update modified pages
- Schema: `pages` table (url, section, hash) instead of `papers`
- Answers cite **live URLs** so students can click through to the source page
- System prompt tuned for campus Q&A: friendly tone, never invents
  deadlines/fees/contacts, points to the right office when it doesn't know

## Keeping it fresh
Re-run `python crawl.py && python embed.py` weekly (cron). Unchanged pages are
skipped via content hash; only new/edited pages get re-chunked and re-embedded.

## Phase 1 milestones
- [ ] Crawl 500–1000 pages, verify section coverage (admissions, records, aid)
- [ ] 50-question golden eval set (real student questions)
- [ ] RAGAS eval with Ollama as judge
- [ ] Thumbs up/down feedback wired to query_log.user_feedback
