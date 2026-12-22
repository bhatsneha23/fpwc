import logging
import re
from time import perf_counter

from app.services.answer_validator import abstain, validate
from app.services.embeddings import generate_question_embedding
from app.services.llm import generate_answer
from app.services.reranker import rerank_chunks
from app.services.retrieval import retrieve
from app.services.source_text import resolve_sources


log = logging.getLogger("study_chat")


def explicit_definition(question, context):
    """Recover only a complete source sentence explicitly defining the requested term."""
    match = re.fullmatch(
        r"(?:what is|define) (?:an? |the )?([\w-]+(?: [\w-]+){0,4})[?.]?", question.strip(), re.I
    )
    if not match:
        return None
    term = re.escape(match[1])
    definition = re.compile(
        rf"(?:an? |the )?{term} (?:is defined as|means) .+|"
        rf"(?:an? |the )?{term} is (?:just )?(?:an? |the ).+",
        re.I,
    )
    for passage in context:
        sentences = re.split(r"(?<=[.!?])\s+", passage["text"])
        for i, sentence in enumerate(sentences):
            if not sentence.endswith(".") or len(sentence) > 350 or not definition.fullmatch(sentence):
                continue
            # Plain "X is a ..." can describe an example. Require a definition
            # cue in the preceding sentence unless the wording is explicit.
            cue = i and re.search(rf"\bdefinition of (?:an? |the )?{term}\.$", sentences[i - 1], re.I)
            if not cue and not re.match(
                rf"(?:an? |the )?{term} (?:is defined as|means) ", sentence, re.I
            ):
                continue
            return {"answer": sentence, "sources": [passage["source"]], "grounded": True}
    return None


def ask_question(question, session_id):
    start = perf_counter()
    vector = generate_question_embedding(question)
    embedded = perf_counter()
    rows = retrieve(vector, session_id)
    retrieved = perf_counter()
    log.info(
        "Embedding %.2fs | search %.2fs | %d candidates",
        embedded - start,
        retrieved - embedded,
        len(rows),
    )
    warnings = []
    ranked = rerank_chunks(question, resolve_sources(rows, warnings))
    log.info("Reconstruction and reranking %.2fs | %d selected", perf_counter() - retrieved, len(ranked))
    context = []
    for i, chunk in enumerate(ranked, 1):
        source = dict(
            chunk["source"],
            chunk_text=chunk["text"],
            similarity=chunk["similarity"],
            reranker_score=chunk["rerank_score"],
        )
        log.info(
            "Passage %d | %s | page/start %s | cosine %.3f | reranker %.3f",
            i,
            source["type"],
            source.get("page_no", source.get("start_time")),
            source["similarity"],
            source["reranker_score"],
        )
        context.append({"id": i, "source": source, "text": chunk["text"]})

    result = abstain()
    if context:
        start = perf_counter()
        claims = generate_answer(question, context)
        generated = perf_counter()
        log.info("Generation %.2fs | %d claims", generated - start, len(claims))
        result = validate(question, context, claims)
        log.info("Validation %.2fs", perf_counter() - generated)
        if not result["grounded"]:
            direct = explicit_definition(question, context)
            if direct:
                log.info("Using a verbatim definition from a selected passage")
                result = direct
        result["retrieved_chunks"] = [item["source"] for item in context]
    if warnings:
        result["mapping_warnings"] = warnings
    return result
