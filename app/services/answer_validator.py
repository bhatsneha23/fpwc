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
    for claim in claims:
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
            return abstain("quote mismatch or empty explanation")
        claim.quote = quote
        numbers = r"[-+]?\d+(?:\.\d+)?"
        if set(re.findall(numbers, sentence)) - set(re.findall(numbers, quote)):
            return abstain("number missing from quote")
        if sentence not in sentences:
            sentences.append(sentence)
        if passage["source"] not in sources:
            sources.append(passage["source"])
    if not verify_claims(question, claims, context):
        return abstain("Qwen rejected the explanation")
    return dict(answer=" ".join(sentences), sources=sources, grounded=True)
