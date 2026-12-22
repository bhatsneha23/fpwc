import math
from functools import lru_cache

from app.config import FINAL_TOP_K, RERANKER_MODEL
from app.database.postgres import BackendError


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL)


def rerank_chunks(question, chunks):

    if not chunks:
        return []

    unique = {}
    for chunk in sorted(chunks, key=lambda c: c["similarity"], reverse=True):
        unique.setdefault(chunk["text"], chunk)
    chunks = list(unique.values())
    pairs = [(question, chunk["text"]) for chunk in chunks]

    try:
        scores = [float(score) for score in reranker().predict(pairs)]
        if len(scores) != len(chunks) or not all(map(math.isfinite, scores)):
            raise ValueError
    except Exception:
        raise BackendError("Reranking model unavailable.") from None

    ranked_chunks = []

    for chunk, score in zip(chunks, scores):
        item = chunk.copy()
        item["rerank_score"] = float(score)

        ranked_chunks.append(item)

    ranked_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

    return ranked_chunks[: min(5, FINAL_TOP_K)]
