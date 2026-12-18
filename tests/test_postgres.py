"""Optional isolated PostgreSQL fixture. Never connects to DATABASE_URL."""
import tempfile
from pathlib import Path
import pytest
import psycopg
from app import config
from app.services.retrieval import retrieve
from tests.test_chat import models, client, body, respond, pdf, video


def test_pgvector(monkeypatch, models):
    pgserver = pytest.importorskip("pgserver")
    with tempfile.TemporaryDirectory() as tmp:
        server = pgserver.get_server(Path(tmp) / "db")
        try:
            url = server.get_uri()
            monkeypatch.setattr(config, "DATABASE_URL", url)
            monkeypatch.setattr(config, "TEXT_COLUMNS", dict(pdf="body", transcript="body"))
            monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", .5)
            v = [1] + [0] * 383
            with psycopg.connect(url) as conn:
                conn.execute("""
                    CREATE EXTENSION IF NOT EXISTS vector;
                    CREATE TABLE documents(doc_id int,session_id text);
                    INSERT INTO documents VALUES(1,'A'),(2,'A'),(3,'B');
                    CREATE TABLE pdf_embeddings(doc_id int,chunk_index int,page_no int,
                        embedding vector(384),body text);
                    CREATE TABLE transcript_embeddings(doc_id int,chunk_index int,start_time int,
                        end_time int,embedding vector(384),body text);
                """)
                conn.execute("""INSERT INTO pdf_embeddings VALUES
                    (1,1,1,%s,%s),(1,2,2,%s,'below threshold'),(3,1,3,%s,'other session')""",
                             (str([4,3]+[0]*382),pdf["text"],str(v[::-1]),str(v)))
                conn.execute("INSERT INTO transcript_embeddings VALUES(2,1,4,9,%s,%s)",
                             (str(v), video["text"]))
            assert [r["text"] for r in retrieve(v,"A")] == [pdf["text"],video["text"]]
            assert retrieve(v, "unknown") == []
            respond(models, [video["text"],pdf["text"]])
            assert client.post("/api/chat",json=body).json()["sources"] == [
                dict(type="transcript",doc_id="2",start_time=4,end_time=9),
                dict(type="pdf",doc_id="1",page_no=1)]
        finally:
            server.cleanup()
