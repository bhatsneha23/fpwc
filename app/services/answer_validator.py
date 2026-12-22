import logging
import re

from app.services.llm import verify_claims


log = logging.getLogger("study_chat")


def abstain(reason=None):
    if reason:
        log.info("Abstained: %s", reason)
    return {
        "answer": "That information is not available in the provided materials.",
        "sources": [],
        "grounded": False,
    }


def validate(question, context, claims):
    if not claims:
        return abstain("Qwen returned no claims")
    sentences, sources = [], []
    candidates = []
    for index, claim in enumerate(claims, 1):
        if not 1 <= claim.id <= len(context):
            return abstain("invalid passage ID")
        passage = context[claim.id - 1]
        quote = claim.quote.strip()
        sentence = claim.explanation.strip()
        # Accept punctuation added at the end of a quoted fragment, but always
        # send the actual source span to the verifier.
        if quote and quote not in passage["text"] and quote.endswith("."):
            quote = quote[:-1].rstrip()
        if not sentence or not quote or quote not in passage["text"]:
            log.info("Claim %d rejected: quote mismatch or empty explanation", index)
            continue

        numbers = r"[-+]?\d+(?:\.\d+)?"
        if set(re.findall(numbers, sentence)) - set(re.findall(numbers, quote)):
            log.info("Claim %d rejected: number missing from quote", index)
            continue
        candidates.append((index, claim.model_copy(update={"quote": quote, "explanation": sentence})))
    if not candidates:
        return abstain("no claims passed citation checks")
    verdict = verify_claims(question, [claim for _, claim in candidates], context)
    for (index, claim), accepted in zip(candidates, verdict.supported, strict=True):
        log.info("Claim %d | passage %d | supported %s", index, claim.id, accepted)
        if not accepted:
            continue
        sentence = claim.explanation
        passage = context[claim.id - 1]
        if sentence not in sentences:
            sentences.append(sentence)
        if passage["source"] not in sources:
            sources.append(passage["source"])
    if not sentences:
        return abstain("Qwen rejected all explanations")
    result = dict(answer=" ".join(sentences), sources=sources, grounded=True)
    if not verdict.complete or not all(verdict.supported) or len(candidates) != len(claims):
        result["partial"] = True
    return result
