"""Optional isolated PostgreSQL fixture. Never connects to DATABASE_URL."""

import tempfile
from uuid import uuid4
from pathlib import Path

import psycopg
import pytest

from app import check, config
from chatbot_service import get_chatbot_response
from app.services.retrieval import retrieve
from app.services.source_text import load_transcript_chunks
from tests.test_chat import body, client, pdf, respond, video


def test_pgvector(monkeypatch, models, capsys):
    pgserver = pytest.importorskip("pgserver")
    with tempfile.TemporaryDirectory() as tmp:
        server = pgserver.get_server(Path(tmp) / "db")
        try:
            url = server.get_uri()
            monkeypatch.setattr(config, "DATABASE_URL", url)
            monkeypatch.setattr(config, "TEXT_COLUMNS", dict(pdf="body", transcript="body"))
            monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.5)
            v = [1] + [0] * 383
            with psycopg.connect(url) as conn:
                conn.execute("""
                    CREATE EXTENSION IF NOT EXISTS vector;
                    CREATE TABLE documents(doc_id int,session_id text,doc_name text,source_path text);
                    INSERT INTO documents(doc_id,session_id,doc_name) VALUES(1,'A','book'),(2,'A','lecture'),(3,'B','other');
                    CREATE TABLE pdf_embeddings(doc_id int,chunk_index int,page_no int,
                        embedding vector(384),body text,emb_model text DEFAULT 'BAAI/bge-small-en-v1.5');
                    CREATE TABLE transcript_embeddings(doc_id int,chunk_index int,start_time numeric,
                        end_time numeric,embedding vector(384),body text,emb_model text DEFAULT 'BAAI/bge-small-en-v1.5');
                """)
                conn.execute(
                    """INSERT INTO pdf_embeddings VALUES
                    (1,1,1,%s,%s),(1,2,2,%s,'below threshold'),(3,1,3,%s,'other session')""",
                    (str([4, 3] + [0] * 382), pdf["text"], str(v[::-1]), str(v)),
                )
                conn.execute(
                    "INSERT INTO transcript_embeddings VALUES(2,1,4,9,%s,%s)", (str(v), video["text"])
                )
                conn.execute(
                    "INSERT INTO pdf_embeddings VALUES(1,3,3,%s,'wrong model','other')", (str(v),)
                )
            assert [r["text"] for r in retrieve(v, "A")] == [video["text"], pdf["text"]]
            assert retrieve(v, "unknown") == []
            respond(models, [pdf["text"], video["text"]])
            sources = client.post("/api/chat", json=body).json()["sources"]
            assert [s["doc_name"] for s in sources] == ["book", "lecture"]
            assert sources[0]["page_no"] == 1
            assert sources[1]["start_time"] == 4 and sources[1]["end_time"] == 9
            # Call the public service against the same isolated vector database.
            session = uuid4()
            with psycopg.connect(url) as conn:
                conn.execute("UPDATE documents SET session_id = %s WHERE session_id = 'A'", (str(session),))
            result = get_chatbot_response(body["question"], session)
            assert result["grounded"] and result["sources"] == sources
            models.reset_mock()
            missing = get_chatbot_response(body["question"], str(uuid4()))
            assert not missing["grounded"] and missing["sources"] == []
            models.assert_not_called()
            # A separate session simulates extra embedding rows without changing the files.
            root = Path(__file__).resolve().parents[1] / "sources"
            monkeypatch.setattr(config, "SOURCE_ROOT", root)
            monkeypatch.setattr(config, "CHUNK_INDEX_BASE", 1)
            monkeypatch.setattr(config, "TEXT_COLUMNS", dict(pdf=None, transcript=None))
            segments = load_transcript_chunks(root / "05_chunks.json")
            with psycopg.connect(url) as conn:
                conn.execute("""INSERT INTO documents VALUES
                    (4,'C','Physics','05_chunks.json'), (5,'C','Book','v1chap4.pdf')""")
                conn.execute("INSERT INTO pdf_embeddings VALUES(5,1,1,%s)", (str(v),))
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO transcript_embeddings VALUES(4,%s,%s,%s,%s)",
                        [
                            (i, seg["start"], seg["end"], str(v))
                            for i, seg in enumerate(segments + segments[:5], 1)
                        ],
                    )
            with check.get_connection() as conn:
                assert conn.execute("SHOW transaction_read_only").fetchone()[0] == "on"
                assert not check.audit(conn, check.inspect_schema(conn), "C")
            report = capsys.readouterr().out
            assert "transcript: 42/47" in report
            assert report.count("Unverified") == 5
        finally:
            server.cleanup()
