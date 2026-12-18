from functools import lru_cache
from app.database.postgres import BackendError

from app.config import RERANKER_MODEL, FINAL_TOP_K

@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER_MODEL)


def rerank_chunks(question, chunks):

    if not chunks:
        return []

    pairs = [
        (question, chunk["text"])
        for chunk in chunks
    ]

    try:
        scores = reranker().predict(pairs)
    except Exception:
        raise BackendError("Reranking model unavailable.") from None

    ranked_chunks = []

    for chunk, score in zip(chunks, scores):

        item = chunk.copy()
        item["rerank_score"] = float(score)

        ranked_chunks.append(item)

    ranked_chunks.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return ranked_chunks[:FINAL_TOP_K]