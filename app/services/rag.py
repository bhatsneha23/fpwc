from app.services.embeddings import generate_question_embedding
from app.services.retrieval import retrieve
from app.services.reranker import rerank_chunks
from app.services.source_text import resolve_sources
from app.services.llm import generate_answer
from app.services.answer_validator import abstain, validate, terms


def ask_question(question, session_id):
    rows = retrieve(generate_question_embedding(question), session_id)
    ranked = rerank_chunks(question, resolve_sources(rows))
    context = []
    remaining = 10000
    for chunk in ranked:
        if not terms(question).intersection(terms(chunk["text"])):
            continue
        if len(chunk["text"]) > remaining:
            continue
        context.append({"id": len(context) + 1, "source": chunk["source"], "text": chunk["text"]})
        remaining -= len(chunk["text"])
    if not context:
        return abstain()
    return validate(question, context, generate_answer(question, context))
