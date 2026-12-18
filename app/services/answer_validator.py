import re

STOP = set("a an the is are was were be do does did can could would i you me we it of for to on in by and or with from about how why where who when what which explain describe tell give define simple words please this that these those according materials video pdf transcript lecture".split())


def terms(text):
    return set(re.findall(r"\w+", text.casefold())) - STOP


def abstain():
    return {"answer": "That information is not available in the provided materials.",
            "sources": [], "grounded": False}


def validate(question, context, claims):
    sentences, sources = [], []
    for claim in claims:
        if not 1 <= claim.id <= len(context):
            return abstain()
        passage = context[claim.id - 1]
        quote = claim.quote.strip()
        # Only whole sentences or complete transcript fragments are admissible.
        if not quote or quote not in re.split(r"(?<=[.!?])\s+", passage["text"]):
            return abstain()
        if not terms(question).intersection(terms(passage["text"])):
            return abstain()
        if quote not in sentences:
            sentences.append(quote)
        if passage["source"] not in sources:
            sources.append(passage["source"])
    answer = " ".join(sentences)
    if not terms(question).intersection(terms(answer)):
        return abstain()
    return dict(answer=answer, sources=sources, grounded=True)
