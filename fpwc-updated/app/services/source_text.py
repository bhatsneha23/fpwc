import json
import math
import re
from pathlib import Path

import pymupdf


def clean_text(text):
    if not text:
        return ""

    text = str(text)
    text = re.sub(
        r"\[(?:music|laugh|laughter|pause|silence|speaker|unknown)\]", "", text, flags=re.IGNORECASE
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
                chunks.append({"page": page_number, "text": text})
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

    if isinstance(data, dict):
        data = data.get("chunks")
    if not isinstance(data, list):
        raise ValueError("Expected a transcript chunk array")

    for item in data:
        # Keep malformed slots in place so later indexes cannot shift.
        try:
            start, end = float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            start = end = math.nan
        text = item.get("text") if isinstance(item, dict) else None
        chunks.append(
            {"start": start, "end": end, "text": clean_text(text) if isinstance(text, str) else ""}
        )

    return chunks


def create_pdf_references(pages):
    WINDOW = 60
    OVERLAP = 20

    references = []

    for page in pages:
        words = page["text"].split()

        if len(words) <= WINDOW:
            references.append({"page": page["page"], "text": page["text"]})
            continue

        start = 0

        while start < len(words):
            end = min(start + WINDOW, len(words))
            text = " ".join(words[start:end])

            if len(text.split()) >= 30:
                references.append({"page": page["page"], "text": text})

            if end >= len(words):
                break

            start = end - OVERLAP

    return references


def resolve_sources(rows, warnings=None):
    from app import config
    from app.database.postgres import BackendError

    cache = {}
    results = []
    for row in rows:
        try:
            kind = row["type"]
            source = {"type": kind, "doc_id": str(row["doc_id"])}
            if row.get("doc_name"):
                source["doc_name"] = row["doc_name"]
            if kind == "pdf":
                if row["page_no"] is not None:
                    source["page_no"] = int(row["page_no"])
            else:
                for field in ("start_time", "end_time"):
                    value = row[field]
                    if value is not None:
                        source[field] = float(
                            value.total_seconds() if hasattr(value, "total_seconds") else value
                        )
                if not (0 <= source["start_time"] < source["end_time"] < math.inf):
                    raise ValueError
            if "text" in row:
                text = clean_text(row["text"])
            else:
                if not config.SOURCE_ROOT or not row["source_path"]:
                    raise BackendError("Check SOURCE_ROOT and documents.source_path.")
                root = Path(config.SOURCE_ROOT).resolve(strict=True)
                relative = Path(row["source_path"])
                if relative.parts[:1] == ("sources",) and root.name == "sources":
                    relative = Path(*relative.parts[1:])
                path = (root / relative).resolve(strict=True)
                if not path.is_relative_to(root) or path.suffix.lower() != (
                    ".pdf" if kind == "pdf" else ".json"
                ):
                    raise ValueError
                if path not in cache:
                    cache[path] = (
                        create_pdf_references(load_pdf_chunks(path))
                        if kind == "pdf"
                        else load_transcript_chunks(path)
                    )
                if kind == "pdf" and "page_no" not in source:
                    raise ValueError
                if not isinstance(row["chunk_index"], int):
                    raise ValueError
                index = row["chunk_index"] - config.CHUNK_INDEX_BASE
                if index < 0:
                    raise ValueError
                chunk = cache[path][index]
                if kind == "transcript":
                    # Both endpoints must uniquely identify the indexed segment.
                    matches = [
                        i
                        for i, segment in enumerate(cache[path])
                        if abs(segment["start"] - source["start_time"]) <= 0.001
                        and abs(segment["end"] - source["end_time"]) <= 0.001
                    ]
                    if matches != [index]:
                        raise ValueError
                for key, field in (("page_no", "page"), ("start_time", "start"), ("end_time", "end")):
                    if key in source and abs(source[key] - chunk[field]) > 0.001:
                        raise ValueError
                    if field in chunk:
                        source[key] = chunk[field]
                text = chunk["text"]
            if not text:
                raise ValueError
            results.append(
                dict(
                    source=source,
                    text=text,
                    similarity=float(row["similarity"]) if row["similarity"] is not None else None,
                )
            )
        except (
            BackendError,
            OSError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            AttributeError,
            RuntimeError,
            OverflowError,
        ):
            message = (
                f"Unverified {row.get('type')} doc_id={row.get('doc_id')} "
                f"chunk_index={row.get('chunk_index')}. Check source, index and location."
            )
            if warnings is None:
                raise BackendError(message) from None
            warnings.append(message)
    return results
