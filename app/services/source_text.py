import json
import re
from pathlib import Path

import pymupdf


def clean_text(text):
    if not text:
        return ""

    text = str(text)
    text = re.sub(
        r"\[(?:music|laugh|laughter|pause|silence|speaker|unknown)\]",
        "",
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_pdf_chunks(pdf_path):
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(pdf_path)

    chunks = []

    try:
        for page_number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))

            if text:
                chunks.append({
                    "page": page_number,
                    "text": text
                })
    finally:
        doc.close()

    if not chunks:
        raise ValueError("No text found in PDF.")

    return chunks


def load_transcript_chunks(json_path):
    json_path = Path(json_path)

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    chunks = []

    for item in data:
        text = clean_text(item.get("text", ""))

        if text:
            chunks.append({
                "start": float(item["start"]),
                "end": float(item["end"]),
                "text": text
            })

    return chunks
def create_pdf_references(pages):
    WINDOW = 60
    OVERLAP = 20

    references = []

    for page in pages:
        words = page["text"].split()

        if len(words) <= WINDOW:
            references.append({
                "page": page["page"],
                "text": page["text"]
            })
            continue

        start = 0

        while start < len(words):
            end = min(start + WINDOW, len(words))
            text = " ".join(words[start:end])

            if len(text.split()) >= 30:
                references.append({
                    "page": page["page"],
                    "text": text
                })

            if end >= len(words):
                break

            start = end - OVERLAP

    return references


def resolve_sources(rows):
    from app import config
    from app.database.postgres import BackendError

    cache = {}
    results = []
    for row in rows:
        try:
            kind = row["type"]
            source = {"type": kind, "doc_id": str(row["doc_id"])}
            if kind == "pdf":
                if row["page_no"] is not None:
                    source["page_no"] = int(row["page_no"])
            else:
                for field in ("start_time", "end_time"):
                    value = row[field]
                    if value is not None:
                        source[field] = float(value.total_seconds() if hasattr(value, "total_seconds") else value)
            if "text" in row:
                text = clean_text(row["text"])
            else:
                if not config.SOURCE_ROOT or not row["source_path"]:
                    raise BackendError("Check SOURCE_ROOT and documents.source_path.")
                root = Path(config.SOURCE_ROOT).resolve(strict=True)
                path = (root / row["source_path"]).resolve(strict=True)
                if not path.is_relative_to(root) or path.suffix.lower() != (".pdf" if kind == "pdf" else ".json"):
                    raise ValueError
                if path not in cache:
                    cache[path] = (create_pdf_references(load_pdf_chunks(path)) if kind == "pdf"
                                   else load_transcript_chunks(path))
                index = int(row["chunk_index"]) - config.CHUNK_INDEX_BASE
                if index < 0:
                    raise ValueError
                chunk = cache[path][index]
                for key, field in (("page_no", "page"), ("start_time", "start"), ("end_time", "end")):
                    if key in source and abs(source[key] - chunk[field]) > 0.001:
                        raise ValueError
                    if field in chunk:
                        source[key] = chunk[field]
                text = chunk["text"]
            if not text:
                raise ValueError
            results.append(dict(source=source, text=text, similarity=float(row["similarity"])))
        except BackendError:
            raise
        except Exception:
            raise BackendError("Check source files, text, chunk indexes and locations.") from None
    return results
