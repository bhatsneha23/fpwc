from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from app.services.rag import ask_question
from app.database.postgres import BackendError

router = APIRouter()


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    session_id: str = Field(min_length=1, max_length=256)
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    type: Literal["pdf", "transcript"]
    doc_id: str
    page_no: int | None = None
    start_time: float | None = None
    end_time: float | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    grounded: bool


@router.post("/api/chat", response_model=ChatResponse, response_model_exclude_none=True)
def chat(request: ChatRequest):
    try:
        return ask_question(request.question, request.session_id)
    except BackendError as exc:
        raise HTTPException(exc.status, str(exc)) from None
