"""
Embed all un-embedded chunks with bge-m3 (local, free, CPU-capable).
Usage:  python embed.py
Re-runnable: only processes chunks where embedding IS NULL.
"""
import psycopg
from sentence_transformers import SentenceTransformer

from config import DB_DSN, EMBED_MODEL, EMBED_BATCH


def main():
    model = SentenceTransformer(EMBED_MODEL)  # downloads once (~2.2 GB), then cached
    with psycopg.connect(DB_DSN) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks WHERE embedding IS NULL")
        total = cur.fetchone()[0]
        print(f"{total} chunks to embed")
        done = 0
        while True:
            cur.execute(
                "SELECT id, content FROM chunks WHERE embedding IS NULL LIMIT %s",
                (EMBED_BATCH,),
            )
            rows = cur.fetchall()
            if not rows:
                break
            ids = [r[0] for r in rows]
            texts = [r[1] for r in rows]
            vecs = model.encode(texts, normalize_embeddings=True)
            for cid, vec in zip(ids, vecs):
                cur.execute(
                    "UPDATE chunks SET embedding = %s WHERE id = %s",
                    (vec.tolist(), cid),
                )
            conn.commit()
            done += len(rows)
            print(f"  {done}/{total}", end="\r")
    print(f"\nDone: {done} chunks embedded.")


if __name__ == "__main__":
    main()
