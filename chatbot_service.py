"""Public Python entry point for the study chatbot."""

from uuid import UUID

from app.database.postgres import BackendError
from app.services import rag

__all__ = ["get_chatbot_response", "BackendError"]


def get_chatbot_response(question: str, session_id: str | UUID) -> dict:
    """Answer one question using an already authorized learning session.

    The caller must check student access before calling this synchronous function.
    Pass a UUID object or its hyphenated/compact string representation.

    Returns a dictionary with answer, grounded and sources. An unsupported
    question returns grounded=False. Optional fields include partial,
    retrieved_chunks and mapping_warnings.

    Raises ValueError for invalid inputs and BackendError for service failures.
    """
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
        raise ValueError("Question must contain 1 to 2000 characters after trimming.")

    if isinstance(session_id, str):
        value = session_id.strip().lower()
        try:
            session_id = UUID(value)
        except ValueError:
            raise ValueError("A valid learning session UUID is required.") from None
        if value not in (str(session_id), session_id.hex):
            raise ValueError("A valid learning session UUID is required.")
    elif not isinstance(session_id, UUID):
        raise ValueError("A valid learning session UUID is required.")

    return rag.ask_question(question.strip(), str(session_id))
