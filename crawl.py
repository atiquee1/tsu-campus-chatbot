"""
Crawl www.tnstate.edu (public pages) → clean text → Postgres.
Usage:
    python crawl.py                 # crawl from sitemap (preferred)
    python crawl.py --seed          # BFS crawl from homepage if no sitemap
    python crawl.py --max 500       # limit pages

Polite crawler: respects robots.txt, 1 req/sec, identifies itself.
100% free stack: requests + trafilatura (content extraction).
"""
import argparse
import hashlib
import re
import time
import urllib.robotparser
from collections import deque
from urllib.parse import urljoin, urlparse, urldefrag

import psycopg
import requests
import trafilatura

from config import DB_DSN, CHUNK_TOKENS, CHUNK_OVERLAP

BASE = "https://www.tnstate.edu"
USER_AGENT = "TSU-Chatbot-Crawler/1.0 (student research project)"
CRAWL_DELAY = 1.0  # seconds between requests

SKIP_EXT = re.compile(r"\.(jpg|jpeg|png|gif|svg|css|js|ico|mp4|mp3|zip|docx?|xlsx?|pptx?)$", re.I)

# Skip junk: nav fragments, test/duplicate/dated pages, backups
SKIP_URL = re.compile(
    r"(_breadcrumb|_leftnav|_rightnav|_topnav|_footer|_header)"
    r"|(remove\d*|test\d*|backup|_old|_bak|copy)"
    r"|(index_?\d{2,}|index_\d{4}_\d{4}|index_redesign|_redesign)"
    r"|(/t\d?\.aspx$|/AFrame\.aspx)",
    re.I,
)

# Sections students actually ask about — crawled first when --priority is used
PRIORITY_SECTIONS = [
    "admissions", "financial_aid", "financialaid", "records", "registrar",
    "academics", "academic_affairs", "tuition", "bursar", "housing",
    "residence_life", "scholarships", "advising", "registration",
    "graduate", "undergraduate", "academic_programs", "majors",
    "student", "current_students", "future_students", "about_tsu",
]


def is_junk(url):
    return bool(SKIP_URL.search(url))


def priority_rank(url):
    """Lower = crawled earlier. Priority-section URLs sort to the front."""
    path = urlparse(url).path.lower()
    for i, sec in enumerate(PRIORITY_SECTIONS):
        if f"/{sec}" in path:
            return i
    return len(PRIORITY_SECTIONS)


def allowed(rp, url):
    try:
        return rp.can_fetch(USER_AGENT, url)
    except Exception:
        return True


def get_robots():
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{BASE}/robots.txt")
    try:
        rp.read()
    except Exception:
        pass
    return rp


def fetch(url, session):
    try:
        r = session.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
        if r.status_code == 200 and "text/html" in r.headers.get("content-type", ""):
            return r.text
    except requests.RequestException:
        pass
    return None


def sitemap_urls(session):
    """Collect URLs from sitemap.xml (and nested sitemaps)."""
    urls, queue = [], deque([f"{BASE}/sitemap.xml"])
    seen = set()
    while queue:
        sm = queue.popleft()
        if sm in seen:
            continue
        seen.add(sm)
        try:
            r = session.get(sm, timeout=20, headers={"User-Agent": USER_AGENT})
            if r.status_code != 200:
                continue
            locs = re.findall(r"<loc>\s*(.*?)\s*</loc>", r.text)
            for loc in locs:
                if loc.endswith(".xml"):
                    queue.append(loc)
                elif loc.startswith(BASE) and not SKIP_EXT.search(loc) and not is_junk(loc):
                    urls.append(loc)
        except requests.RequestException:
            continue
    return list(dict.fromkeys(urls))  # dedupe, keep order


def extract_links(html, current_url):
    links = re.findall(r'href=["\'](.*?)["\']', html)
    out = []
    for href in links:
        url, _ = urldefrag(urljoin(current_url, href))
        if url.startswith(BASE) and not SKIP_EXT.search(url):
            out.append(url)
    return out


def section_of(url):
    """First path segment as section, e.g. /admissions/... → 'admissions'."""
    path = urlparse(url).path.strip("/")
    return path.split("/")[0] if path else "home"


def rough_tokens(text):
    return int(len(text.split()) / 0.75)


def chunk_text(text):
    """Sliding-window chunking over clean page text."""
    words = text.split()
    step = int((CHUNK_TOKENS - CHUNK_OVERLAP) * 0.75)
    size = int(CHUNK_TOKENS * 0.75)
    for start in range(0, max(len(words), 1), step):
        piece = " ".join(words[start:start + size]).strip()
        if rough_tokens(piece) > 50:
            yield piece
        if start + size >= len(words):
            break


def upsert_page(cur, url, title, section, text):
    h = hashlib.sha256(text.encode()).hexdigest()
    cur.execute("SELECT id, content_hash FROM pages WHERE url = %s", (url,))
    row = cur.fetchone()
    if row and row[1] == h:
        return None  # unchanged
    if row:
        cur.execute("DELETE FROM chunks WHERE page_id = %s", (row[0],))
        cur.execute(
            "UPDATE pages SET title=%s, section=%s, content_hash=%s, crawled_at=now() WHERE id=%s",
            (title, section, h, row[0]),
        )
        return row[0]
    cur.execute(
        "INSERT INTO pages (url, title, section, content_hash) VALUES (%s,%s,%s,%s) RETURNING id",
        (url, title, section, h),
    )
    return cur.fetchone()[0]


def crawl(max_pages=1000, use_seed=False, priority=False):
    session = requests.Session()
    rp = get_robots()

    if use_seed:
        to_visit, urls_known = deque([BASE]), {BASE}
        url_iter = None
    else:
        sm = sitemap_urls(session)
        print(f"Sitemap URLs found (after junk filter): {len(sm)}")
        if not sm:
            print("No sitemap — falling back to seed crawl.")
            return crawl(max_pages, use_seed=True)
        if priority:
            sm.sort(key=priority_rank)
            print(f"Priority mode: crawling student-facing sections first")
        url_iter = iter(sm)
        to_visit, urls_known = None, set(sm)

    done = 0
    with psycopg.connect(DB_DSN) as conn, conn.cursor() as cur:
        while done < max_pages:
            if url_iter is not None:
                url = next(url_iter, None)
                if url is None:
                    break
            else:
                if not to_visit:
                    break
                url = to_visit.popleft()

            if not allowed(rp, url):
                continue
            html = fetch(url, session)
            time.sleep(CRAWL_DELAY)
            if not html:
                continue

            text = trafilatura.extract(html, include_tables=True) or ""
            title_m = re.search(r"<title>(.*?)</title>", html, re.S | re.I)
            title = (title_m.group(1).strip() if title_m else url)[:300]

            if rough_tokens(text) > 120:  # skip thin/near-empty pages
                page_id = upsert_page(cur, url, title, section_of(url), text)
                if page_id is not None:
                    n = 0
                    for piece in chunk_text(text):
                        cur.execute(
                            "INSERT INTO chunks (page_id, content, token_count) VALUES (%s,%s,%s)",
                            (page_id, piece, rough_tokens(piece)),
                        )
                        n += 1
                    conn.commit()
                    done += 1
                    print(f"[{done}/{max_pages}] {url}  ({n} chunks)")

            if url_iter is None:  # BFS mode: discover links
                for link in extract_links(html, url):
                    if link not in urls_known and not is_junk(link):
                        urls_known.add(link)
                        to_visit.append(link)
    print(f"Crawl complete: {done} pages stored/updated.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=1000)
    ap.add_argument("--seed", action="store_true", help="BFS from homepage instead of sitemap")
    ap.add_argument("--priority", action="store_true",
                    help="Crawl student-facing sections (admissions, aid, records...) first")
    args = ap.parse_args()
    crawl(max_pages=args.max, use_seed=args.seed, priority=args.priority)
