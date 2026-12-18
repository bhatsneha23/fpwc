from app.services.answer_validator import abstain, validate
from app.services.embeddings import generate_question_embedding
from app.services.llm import generate_answer
from app.services.reranker import rerank_chunks
from app.services.retrieval import retrieve
from app.services.source_text import resolve_sources


def ask_question(question, session_id):
    rows = retrieve(generate_question_embedding(question), session_id)
    warnings = []
    ranked = rerank_chunks(question, resolve_sources(rows, warnings))
    context = []
    for i, chunk in enumerate(ranked, 1):
        source = dict(
            chunk["source"],
            chunk_text=chunk["text"],
            similarity=chunk["similarity"],
            reranker_score=chunk["rerank_score"],
        )
        context.append({"id": i, "source": source, "text": chunk["text"]})

    result = abstain()
    if context:
        result = validate(question, context, generate_answer(question, context))
        result["retrieved_chunks"] = [item["source"] for item in context]
    if warnings:
        result["mapping_warnings"] = warnings
    return result
