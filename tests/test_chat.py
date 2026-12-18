import json
from unittest.mock import Mock
import pytest
import requests
import pymupdf
from fastapi.testclient import TestClient
from app.main import app
from app import config
from app.database.postgres import BackendError
from app.services import embeddings, rag, reranker, llm, source_text, retrieval

client = TestClient(app)
body = {"session_id": "A", "question": "What is blockchain?"}
pdf = dict(type="pdf", doc_id=1, chunk_index=1, page_no=1, similarity=.9,
           text="Blockchain is a distributed ledger.")
video = dict(type="transcript", doc_id=2, chunk_index=1, start_time=4, end_time=9,
             similarity=.8, text="Blockchain connects blocks.")


@pytest.fixture
def models(monkeypatch):
    encoder = Mock()
    encoder.encode.return_value = [1.] + [0.] * 383
    monkeypatch.setattr(embeddings, "model", lambda: encoder)
    ranker = Mock()
    ranker.predict.side_effect = lambda pairs: list(range(len(pairs)))
    monkeypatch.setattr(reranker, "reranker", lambda: ranker)
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    return post


def respond(post, quotes):
    post.return_value.status_code = 200
    claims = [{"id": i, "quote": text} for i, text in enumerate(quotes, 1)]
    post.return_value.json.return_value = {"message": {"content": json.dumps({"claims": claims})}}


def test_embedding(models):
    assert embeddings.generate_question_embedding("hi").shape == (384,)
    embeddings.model().encode.assert_called_once_with("hi", normalize_embeddings=True)
    with pytest.raises(BackendError):
        retrieval.retrieve([1] * 383, "A")


@pytest.mark.parametrize("rows", [[pdf], [video], [pdf, video]])
def test_chat(monkeypatch, models, rows):
    monkeypatch.setattr(rag, "retrieve", lambda v, s: rows if s == "A" else [])
    respond(models, [r["text"] for r in reversed(rows)])
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["grounded"]
    assert [s["type"] for s in result["sources"]] == [r["type"] for r in reversed(rows)]
    payload = models.call_args.kwargs["json"]
    assert payload["model"] == config.OLLAMA_MODEL and payload["stream"] is False


@pytest.mark.parametrize("bad", [{}, {"question":"x"}, dict(body, question=" "), dict(body, session_id=" ")])
def test_validation(bad):
    assert client.post("/api/chat", json=bad).status_code == 422


def test_unsupported(models, monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda v, s: [pdf])
    assert not client.post("/api/chat", json=dict(body, question="Who painted Guernica?")).json()["grounded"]
    models.assert_not_called()
    for quotes in ([], ["Blockchain is cash."], [pdf["text"], video["text"]]):
        respond(models, quotes)
        assert client.post("/api/chat", json=body).json() == rag.abstain()


@pytest.mark.parametrize("error,status", [(requests.Timeout(),504),(requests.ConnectionError(),503),
                                           (404,503),(200,502)])
def test_ollama_errors(models, monkeypatch, error, status):
    monkeypatch.setattr(rag, "retrieve", lambda v, s: [pdf])
    if isinstance(error, int):
        models.return_value.status_code = error
        models.return_value.json.return_value = {}
    else:
        models.side_effect = error
    assert client.post("/api/chat", json=body).status_code == status


def test_db_error(models, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "")
    assert client.post("/api/chat", json=body).status_code == 503


def test_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(config, "CHUNK_INDEX_BASE", 1)
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), pdf["text"])
        doc.save(tmp_path / "a.pdf")
    (tmp_path / "a.json").write_text(json.dumps([dict(text=video["text"], start=4, end=9)]))
    rows = [dict(pdf, source_path="a.pdf"), dict(video, source_path="a.json")]
    for row in rows:
        del row["text"]
    assert [c["text"] for c in source_text.resolve_sources(rows)] == [pdf["text"], video["text"]]
    rows[0]["page_no"] = 2
    with pytest.raises(BackendError):
        source_text.resolve_sources(rows)


def test_unused_source_excluded(models, monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda v, s: [pdf, video])
    respond(models, [video["text"]])
    result = client.post("/api/chat", json=body).json()
    assert result["sources"] == [dict(type="transcript", doc_id="2", start_time=4, end_time=9)]


def test_schema(monkeypatch):
    from app.database.postgres import check_schema
    monkeypatch.setattr(config, "TEXT_COLUMNS", {"pdf": None, "transcript": None})
    with pytest.raises(BackendError, match="source_path"):
        check_schema({"documents": dict(doc_id="integer", session_id="text")})
