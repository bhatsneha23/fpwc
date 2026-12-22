import json
from unittest.mock import Mock

import pymupdf
import pytest
import requests
from fastapi.testclient import TestClient

from app import config
from app.database.postgres import BackendError
from app.main import app
from app.services import embeddings, rag, retrieval, source_text

client = TestClient(app)
body = {"session_id": "A", "question": "What is blockchain?"}
pdf = dict(
    type="pdf",
    doc_id=1,
    chunk_index=1,
    page_no=1,
    similarity=0.9,
    text="Blockchain is a distributed ledger.",
)
video = dict(
    type="transcript",
    doc_id=2,
    chunk_index=1,
    start_time=4,
    end_time=9,
    similarity=0.8,
    text="Blockchain connects blocks.",
)


def respond(post, quotes, supported=True, explanation=None):
    post.return_value.status_code = 200
    claims = [
        {"id": i, "quote": text, "explanation": explanation or text} for i, text in enumerate(quotes, 1)
    ]

    def reply(url, json, timeout):
        data = (
            {"claims": claims}
            if "claims" in json["format"]["properties"]
            else {"supported": [supported] * len(claims), "complete": supported}
        )
        return Mock(status_code=200, json=lambda: {"message": {"content": dumps(data)}})

    from json import dumps

    post.side_effect = reply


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


@pytest.mark.parametrize(
    "bad", [{}, {"question": "x"}, dict(body, question=" "), dict(body, session_id=" ")]
)
def test_validation(bad):
    assert client.post("/api/chat", json=bad).status_code == 422


def test_unsupported(models, monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda v, s: [pdf])
    respond(models, [])
    assert not client.post("/api/chat", json=dict(body, question="Who painted Guernica?")).json()[
        "grounded"
    ]

    for quotes in ([], ["Blockchain is cash."], [pdf["text"], video["text"]]):
        respond(models, quotes)
        result = client.post("/api/chat", json=body).json()
        assert result.pop("retrieved_chunks")
        assert result == rag.abstain()


@pytest.mark.parametrize(
    "error,status",
    [(requests.Timeout(), 504), (requests.ConnectionError(), 503), (404, 503), (200, 502)],
)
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
    assert result["sources"] == [
        dict(
            type="transcript",
            doc_id="2",
            start_time=4,
            end_time=9,
            similarity=0.8,
            reranker_score=1,
            chunk_text=video["text"],
        )
    ]


def test_schema(monkeypatch):
    from app.database.postgres import check_schema

    monkeypatch.setattr(config, "TEXT_COLUMNS", {"pdf": None, "transcript": None})
    with pytest.raises(BackendError, match="source_path"):
        check_schema({"documents": dict(doc_id="integer", session_id="text")})


@pytest.mark.parametrize("kinds", [["pdf"] * 6, ["transcript"] * 6, ["pdf", "transcript"] * 3])
def test_global_top_five(monkeypatch, models, kinds):
    rows = [
        dict(
            pdf if kind == "pdf" else video,
            text=f"Force example {i}.",
            similarity=0.99 - i * 0.05,
            chunk_index=i + 1,
        )
        for i, kind in enumerate(kinds)
    ]
    monkeypatch.setattr(rag, "retrieve", lambda *_: rows + [dict(rows[-1], similarity=0.6)])
    respond(models, [rows[-1]["text"]])
    result = client.post("/api/chat", json=dict(body, question="Explain force")).json()
    selected = result["retrieved_chunks"]
    assert [c["reranker_score"] for c in selected] == [5, 4, 3, 2, 1]
    assert [c["similarity"] for c in selected] == [r["similarity"] for r in rows[:0:-1]]
    assert [c["type"] for c in selected] == kinds[:0:-1]
    assert len(result["sources"]) == 1


def test_real_sources(monkeypatch, models):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "sources"
    monkeypatch.setattr(config, "SOURCE_ROOT", root)
    monkeypatch.setattr(config, "CHUNK_INDEX_BASE", 1)
    segments = source_text.load_transcript_chunks(root / "05_chunks.json")
    pages = source_text.create_pdf_references(source_text.load_pdf_chunks(root / "v1chap4.pdf"))
    assert (len(segments), len(pages)) == (42, 160)
    rows = [
        dict(
            type="transcript",
            doc_id=2,
            doc_name="Lecture",
            chunk_index=i,
            start_time=s["start"],
            end_time=s["end"],
            similarity=0.8,
            source_path="sources/05_chunks.json",
        )
        for i, s in enumerate(segments, 1)
    ]
    assert [c["text"] for c in source_text.resolve_sources(rows)] == [s["text"] for s in segments]
    book = dict(
        type="pdf",
        doc_id=1,
        doc_name="Book",
        chunk_index=1,
        page_no=1,
        source_path="v1chap4.pdf",
        similarity=0.9,
    )
    first = rows[0]
    invalid = [
        dict(first, chunk_index=2),
        dict(first, chunk_index=47),
        dict(first, start_time=None),
        dict(first, end_time=60),
        dict(first, source_path="absent.json"),
    ]
    monkeypatch.setattr(rag, "retrieve", lambda *_: [book, first, *invalid])
    quote = "A FORCE is just a push or a pull"
    respond(models, [quote], explanation="A force means a push or a pull.")
    result = client.post("/api/chat", json=dict(body, question="What is force?")).json()
    assert result["answer"] == "A force means a push or a pull."
    assert len(result["mapping_warnings"]) == 5
    assert result["sources"][0]["end_time"] == 59.41
    assert result["sources"][0]["doc_name"] == "Lecture"
    payload = models.call_args_list[0].kwargs["json"]["messages"][1]["content"]
    assert "05_chunks.json" not in payload
    assert [e["text"] for e in json.loads(payload)["evidence"]] == [
        segments[0]["text"],
        pages[0]["text"],
    ]


def test_unsupported_paraphrase(monkeypatch, models):
    monkeypatch.setattr(rag, "retrieve", lambda *_: [pdf])
    respond(models, [pdf["text"]], supported=False, explanation="Blockchain is centralized.")
    assert not rag.ask_question("What is blockchain?", "A")["grounded"]
    assert models.call_count == 2
    respond(models, [pdf["text"]], explanation="Blockchain has 90 nodes.")
    assert not rag.ask_question("What is blockchain?", "A")["grounded"]
    assert models.call_count == 3


def test_ambiguous_times_and_empty_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(config, "CHUNK_INDEX_BASE", 0)
    row = dict(video, source_path="a.json")
    del row["text"]
    segment = dict(start=4, end=9, text="Verified.")
    path = tmp_path / "a.json"
    path.write_text(json.dumps([segment, segment]))
    with pytest.raises(BackendError):
        source_text.resolve_sources([row])
    path.write_text(json.dumps([dict(start=0, end=3, text=""), segment]))
    assert source_text.resolve_sources([row])[0]["text"] == "Verified."


def test_all_rows_unverified(monkeypatch, models):
    row = dict(video, source_path="missing.json", chunk_index=47)
    del row["text"]
    monkeypatch.setattr(rag, "retrieve", lambda *_: [row])
    result = client.post("/api/chat", json=body).json()
    assert "chunk_index=47" in result.pop("mapping_warnings")[0]
    assert result == rag.abstain()
    models.assert_not_called()


@pytest.mark.parametrize("mode", ["empty", "mismatch", "rejected"])
def test_verbatim_definition_after_abstention(monkeypatch, models, caplog, mode):
    sentence = "A force is just a push or a pull and will denote the force with a capital F."
    row = dict(video, text="We'll begin with the definition of force. " + sentence)
    monkeypatch.setattr(rag, "retrieve", lambda *_: [row])
    quotes = {"empty": [], "mismatch": ["A force is a push."], "rejected": [sentence]}
    respond(models, quotes[mode], supported=False, explanation="A force is heat.")
    with caplog.at_level("INFO", logger="study_chat"):
        result = rag.ask_question("what is force?", "A")
    assert result["grounded"] and result["answer"] == sentence
    assert result["sources"] == result["retrieved_chunks"]
    assert "Generation" in caplog.text and "Validation" in caplog.text
    assert sentence not in caplog.text
    respond(models, [])
    assert not rag.ask_question("What is photosynthesis?", "A")["grounded"]


def test_fragment_punctuation_still_requires_verification(monkeypatch, models):
    row = dict(video, text="A force is just a push or a pull and has a direction.")
    monkeypatch.setattr(rag, "retrieve", lambda *_: [row])
    respond(models, ["A force is just a push or a pull."], supported=False)
    assert not rag.ask_question("What is force?", "A")["grounded"]
    assert models.call_count == 2
    prompt = models.call_args.kwargs["json"]["messages"][1]["content"]
    assert json.loads(prompt)["claims"][0]["quote"] == "A force is just a push or a pull"
