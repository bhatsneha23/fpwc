from functools import lru_cache
import numpy as np
from app.config import EMBEDDING_MODEL
from app.database.postgres import BackendError


@lru_cache(maxsize=1)
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def checked_vector(value):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (384,) or not np.isfinite(vector).all() or not vector.any():
        raise BackendError("Invalid BGE vector.")
    return vector


def generate_question_embedding(question):
    try:
        return checked_vector(model().encode(question, normalize_embeddings=True))
    except Exception:
        raise BackendError("Check BGE availability and 384-dimensional output.") from None
