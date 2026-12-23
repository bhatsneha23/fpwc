import json
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.services import rag
from chatbot_service import BackendError, get_chatbot_response


@pytest.mark.parametrize("question", [None, 42, [], "", " \t\n", "x" * 2001])
def test_invalid_question_stops_before_retrieval(monkeypatch, question):
    pipeline = Mock()
    monkeypatch.setattr(rag, "ask_question", pipeline)
    with pytest.raises(ValueError, match="Question"):
        get_chatbot_response(question, uuid4())
    pipeline.assert_not_called()


@pytest.mark.parametrize("session", [None, False, 42, {}, "", " ", "bad-id", "0-" + "0" * 31])
def test_invalid_session_never_uses_terminal_default(monkeypatch, session):
    pipeline = Mock()
    monkeypatch.setattr(rag, "ask_question", pipeline)
    monkeypatch.setenv("CHAT_SESSION_ID", str(uuid4()))
    with pytest.raises(ValueError, match="UUID"):
        get_chatbot_response("What is force?", session)
    pipeline.assert_not_called()


def test_normalization_and_optional_fields(monkeypatch):
    session = uuid4()
    result = dict(answer="A push.", grounded=True, sources=[{"doc_id": "2"}],
                  partial=True, retrieved_chunks=[], mapping_warnings=["Missing page"])
    pipeline = Mock(return_value=result)
    monkeypatch.setattr(rag, "ask_question", pipeline)
    for value in (session, f" {str(session).upper()} ", session.hex):
        output = get_chatbot_response(question="  " + "x" * 2000, session_id=value)
        pipeline.assert_called_with("x" * 2000, str(session))
        assert json.loads(json.dumps(output)) == result


def test_service_failure_is_not_abstention(monkeypatch):
    monkeypatch.setattr(rag, "ask_question", Mock(side_effect=BackendError("Timeout", 504)))
    with pytest.raises(BackendError) as exc:
        get_chatbot_response("What is force?", uuid4())
    assert exc.value.status == 504
