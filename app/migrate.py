"""One-time, transaction-scoped correction for the December 22 study dump."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from uuid import UUID

import psycopg

from app import config
from app.services.source_text import create_pdf_references, load_pdf_chunks

ROOT = Path(__file__).resolve().parents[1]
# Reject different page segmentation and same-page reordering of the inspected PDF vectors.
WINDOWS = "c899c99e7d05cb24ef849714728917d8a5fd06ae53c9c01b2e4d8dc5ee656a7a"
VECTORS = "02d8c7283a86295709759d3bbbf8efc2f0196b98665bfea435347d8617b5c0fb"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pdf_windows():
    chunks = create_pdf_references(load_pdf_chunks(ROOT / "sources/v1chap4.pdf"))
    digest = hashlib.sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()
    require(digest == WINDOWS, "PDF windows differ from the inspected source. Check extraction version.")
    return chunks


def validate(conn, session, chunks):
    docs = conn.execute("""
        SELECT doc_id, doc_name, doc_type, session_id FROM public.documents
        WHERE doc_id IN (1,2,3) ORDER BY doc_id
    """).fetchall()
    require(
        docs
        == [
            (1, "v1chap4.pdf", "pdf", session),
            (2, "05_chunks.json", "transcript", session),
            (3, "motion.json", "transcript", None),
        ],
        "Unexpected document identities or session.",
    )
    pdf = conn.execute("""
        SELECT chunk_index, page_no, emb_model, embedding::real[], chunk_text
        FROM public.pdf_embeddings WHERE doc_id=1 ORDER BY chunk_index
    """).fetchall()
    require(len(pdf) == len(chunks) == 160, "Expected 160 PDF rows.")
    digest = hashlib.sha256()
    for i, ((idx, page, model, vector, text), chunk) in enumerate(zip(pdf, chunks), 1):
        require(
            idx == i and page == chunk["page"] and model == config.BGE and text in (None, chunk["text"]),
            f"PDF conflict at {i}.",
        )
        require(len(vector) == 384, "Unexpected vector dimensions.")
        digest.update(struct.pack("!384f", *vector))
    require(digest.hexdigest() == VECTORS, "PDF vectors differ from the inspected backup.")

    rows = conn.execute("""
        SELECT doc_id,chunk_index,start_time,end_time,emb_model,embedding::text,
               chunk_text,original_chunk_id
        FROM public.transcript_embeddings WHERE doc_id IN (2,3)
        ORDER BY doc_id,chunk_index
    """).fetchall()
    require(len(rows) == 94, "Expected two sets of 47 transcript rows.")
    for i, (target, source) in enumerate(zip(rows[:47], rows[47:]), 1):
        text, original = source[6:]
        require(
            target[:2] == (2, i)
            and source[:2] == (3, i)
            and target[4] == source[4] == config.BGE
            and source[5]
            and target[5] == source[5]
            and all(
                r[2] is not None and r[3] is not None and 0 <= r[2] < r[3] < math.inf
                for r in (target, source)
            )
            and all(abs(target[j] - source[j]) <= 0.001 for j in (2, 3))
            and text
            and text.strip()
            and original == f"[{i}]"
            and target[6] in (None, text)
            and target[7] in (None, original),
            f"Transcript conflict at {i}.",
        )
    return (sum(r[4] is None for r in pdf), sum(None in r[6:] for r in rows[:47]))


def migrate(url, session, apply=False):
    chunks = pdf_windows()
    with psycopg.connect(url, connect_timeout=5) as conn:
        conn.execute("SET LOCAL lock_timeout = '5s'")
        conn.execute("SET LOCAL search_path = pg_catalog, public")
        conn.execute("""LOCK TABLE public.documents, public.pdf_embeddings,
                     public.transcript_embeddings IN SHARE ROW EXCLUSIVE MODE""")
        conn.execute("ALTER TABLE public.pdf_embeddings ADD COLUMN IF NOT EXISTS chunk_text text")
        counts = validate(conn, session, chunks)
        conn.execute(
            "CREATE TEMP TABLE verified_pdf(idx integer PRIMARY KEY,page integer,body text) ON COMMIT DROP"
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO pg_temp.verified_pdf VALUES (%s,%s,%s)",
                [(i, c["page"], c["text"]) for i, c in enumerate(chunks, 1)],
            )
        conn.execute((ROOT / "migrations/fill_text.sql").read_text(encoding="utf-8"))
        require(validate(conn, session, chunks) == (0, 0), "Incomplete text migration.")
        if not apply:
            conn.rollback()
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=UUID)
    parser.add_argument("--apply", action="store_true", help="Commit changes. Default rolls back.")
    args = parser.parse_args()
    try:
        require(config.DATABASE_URL, "Set DATABASE_URL to a restored copy.")
        pdf, transcript = migrate(config.DATABASE_URL, args.session, args.apply)
    except psycopg.Error as exc:
        parser.exit(
            1,
            f"Migration failed ({type(exc).__name__}). Check restored schema, permissions and connection.\n",
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Migration stopped. {exc}\n")
    print(
        "Committed." if args.apply else "Dry run rolled back.",
        f"Verified 160 PDF and 47 transcript rows. Filled {pdf} PDF and {transcript} transcript rows.",
    )


if __name__ == "__main__":
    main()
