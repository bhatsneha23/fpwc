import re

from app.services.llm import verify_claims


def abstain():
    return {
        "answer": "That information is not available in the provided materials.",
        "sources": [],
        "grounded": False,
    }


def validate(question, context, claims):
    if not claims:
        return abstain()
    sentences, sources = [], []
    for claim in claims:
        if not 1 <= claim.id <= len(context):
            return abstain()
        passage = context[claim.id - 1]
        quote = claim.quote.strip()
        sentence = claim.explanation.strip()
        if not sentence or not quote or quote not in passage["text"]:
            return abstain()
        numbers = r"[-+]?\d+(?:\.\d+)?"
        if set(re.findall(numbers, sentence)) - set(re.findall(numbers, quote)):
            return abstain()
        if sentence not in sentences:
            sentences.append(sentence)
        if passage["source"] not in sources:
            sources.append(passage["source"])
    if not verify_claims(question, claims, context):
        return abstain()
    return dict(answer=" ".join(sentences), sources=sources, grounded=True)
