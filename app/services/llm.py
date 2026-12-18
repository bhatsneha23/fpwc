import json
import requests
from pydantic import BaseModel, Field, ValidationError
from app import config
from app.database.postgres import BackendError
from app.prompts.system_prompt import SYSTEM_PROMPT


class Claim(BaseModel):
    id: int = Field(strict=True, ge=1)
    quote: str = Field(min_length=1, max_length=700)


class Answer(BaseModel):
    claims: list[Claim] = Field(max_length=3)


def generate_answer(question, context):
    payload = {
        "model": config.OLLAMA_MODEL, "stream": False, "think": False,
        "format": Answer.model_json_schema(),
        "options": {"temperature": config.LLM_TEMPERATURE, "num_ctx": 8192, "num_predict": 1024},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"question": question, "evidence": context},
                                                    ensure_ascii=False)}
        ]
    }
    try:
        response = requests.post(config.OLLAMA_BASE_URL + "/api/chat", json=payload,
                                 timeout=(5, config.LLM_TIMEOUT))
        if response.status_code == 404:
            raise BackendError("Check the installed Ollama model and API URL.")
        response.raise_for_status()
        return Answer.model_validate_json(response.json()["message"]["content"]).claims
    except requests.Timeout:
        raise BackendError("Ollama timed out.", 504) from None
    except requests.ConnectionError:
        raise BackendError("Cannot reach Ollama.", 503) from None
    except (requests.RequestException, ValidationError, ValueError, KeyError, TypeError):
        raise BackendError("Invalid Ollama response.", 502) from None
