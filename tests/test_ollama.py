import json
from unittest.mock import Mock

import pytest

from app.database.postgres import BackendError
from app.services import llm
from app.services.answer_validator import validate

context = [{"id": 1, "source": {"type": "pdf"}, "text": "Force is a push or pull."}]
claim = dict(id=1, quote=context[0]["text"], explanation="Force is a push or pull.")


def reply(content, status=200, reason="stop"):
    return Mock(
        status_code=status, json=lambda: {"message": {"content": content}, "done_reason": reason}
    )


@pytest.mark.parametrize(
    "first", [reply("", 400), reply("some prose"), reply('{"claims":[]}', reason="length"), reply("")]
)
def test_json_retry_preserves_evidence_and_verification(models, first):
    models.side_effect = [first, reply(json.dumps({"claims": [claim]})), reply('{"supported":false}')]
    claims = llm.generate_answer("What is force?", context)
    assert not validate("What is force?", context, claims)["grounded"]
    a, b, c = [call.kwargs["json"] for call in models.call_args_list]
    assert "$ref" not in json.dumps(a["format"])
    assert b["format"] == "json" and a["messages"][1] == b["messages"][1]
    assert "supported" in c["format"]["properties"]


def test_verification_rejects_string_boolean(models):
    models.return_value = reply('{"supported":"true"}')
    with pytest.raises(BackendError, match="verification.*bool_type"):
        validate("What is force?", context, [llm.Claim(**claim)])
    assert models.call_count == 2


def test_server_error_does_not_echo_private_content(models):
    models.return_value = reply("secret", 500)
    with pytest.raises(BackendError, match="generation.*HTTP 500") as error:
        llm.generate_answer("What is force?", context)
    assert "secret" not in str(error.value)
    assert models.call_count == 1


def test_retry_keeps_claim_constraints(models):
    models.return_value = reply(json.dumps({"claims": [dict(claim, id=0)]}))
    with pytest.raises(BackendError, match=r"generation.*claims.0.id"):
        llm.generate_answer("What is force?", context)
    assert models.call_count == 2
