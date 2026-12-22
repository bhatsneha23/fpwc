from unittest.mock import Mock
from uuid import uuid4

import pytest

import chatbot
from app import migrate
from app.database.postgres import BackendError
from app.services.answer_validator import abstain


def test_terminal(monkeypatch, capsys):
    entries = iter(["", "first", "second", "third", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(entries))
    ask = Mock(
        side_effect=[
            BackendError("Temporarily unavailable"),
            abstain(),
            {
                "answer": "A push or pull.",
                "sources": [
                    dict(type="pdf", doc_name="Book", page_no=3),
                    dict(type="transcript", doc_name="Lesson", start_time=59.9999, end_time=82.45),
                ],
            },
        ]
    )
    monkeypatch.setattr(chatbot, "ask_question", ask)
    chatbot.chat("A")
    text = capsys.readouterr().out
    assert "Temporarily unavailable" in text and abstain()["answer"] in text
    assert "Book | page 3" in text and "Lesson | 01:00.000 - 01:22.450" in text
    assert [call.args for call in ask.call_args_list] == [(q, "A") for q in ("first", "second", "third")]


def test_migration_is_atomic_and_repeatable(tmp_path, monkeypatch):
    import hashlib
    import struct

    import psycopg

    pgserver = pytest.importorskip("pgserver")
    session = uuid4()
    chunks = migrate.pdf_windows()
    v = [1.0] + [0.0] * 383
    monkeypatch.setattr(migrate, "VECTORS", hashlib.sha256(struct.pack("!384f", *v) * 160).hexdigest())
    server = pgserver.get_server(tmp_path / "db")
    try:
        url = server.get_uri()
        with psycopg.connect(url) as conn:
            conn.execute("""
            CREATE EXTENSION IF NOT EXISTS vector;
            CREATE TABLE documents(doc_id bigint primary key,doc_name text,doc_type text,session_id uuid);
            CREATE TABLE pdf_embeddings(doc_id bigint,chunk_index int,page_no int,emb_model text,embedding vector(384));
            CREATE TABLE transcript_embeddings(doc_id bigint,chunk_index int,start_time float,end_time float,
                emb_model text,embedding vector(384),chunk_text text,original_chunk_id text);
            """)
            conn.execute(
                """INSERT INTO documents VALUES (1,'v1chap4.pdf','pdf',%s),
              (2,'05_chunks.json','transcript',%s),(3,'motion.json','transcript',NULL)""",
                (session, session),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO pdf_embeddings VALUES(1,%s,%s,%s,%s)",
                    [(i, c["page"], migrate.config.BGE, str(v)) for i, c in enumerate(chunks, 1)],
                )
            conn.execute(
                """INSERT INTO transcript_embeddings
                SELECT d,i,i,i+1,%s,%s::vector,CASE WHEN d=3 THEN 'Test' END,
                    CASE WHEN d=3 THEN '['||i||']' END
                FROM generate_series(1,47) i CROSS JOIN generate_series(2,3) d""",
                (migrate.config.BGE, str(v)),
            )
        with pytest.raises(ValueError, match="session"):
            migrate.migrate(url, uuid4(), True)
        assert migrate.migrate(url, session) == (160, 47)
        with psycopg.connect(url) as conn:
            conn.execute(
                "UPDATE transcript_embeddings SET start_time=0 WHERE doc_id=3 AND chunk_index=1"
            )
        with pytest.raises(ValueError, match="Transcript conflict"):
            migrate.migrate(url, session, True)
        with psycopg.connect(url) as conn:
            assert not conn.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_name='pdf_embeddings' AND column_name='chunk_text'"
            ).fetchone()
            conn.execute(
                "UPDATE transcript_embeddings SET start_time=1 WHERE doc_id=3 AND chunk_index=1"
            )
        assert migrate.migrate(url, session, True) == (160, 47)
        assert migrate.migrate(url, session, True) == (0, 0)
    finally:
        server.cleanup()
