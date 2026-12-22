"""Interactive study chat. No web server is required."""

import argparse
import logging
from os import getenv
from time import perf_counter

from app import config
from app.database.postgres import (
    BackendError,
    check_schema,
    get_connection,
    inspect_schema,
)
from app.services.rag import ask_question


def timestamp(value):
    minutes, seconds = divmod(round(value * 1000), 60000)
    return f"{minutes:02d}:{seconds / 1000:06.3f}"


def chat(session):
    print("Ask about your materials. Type /exit to quit. Models load on first use.")
    while True:
        question = input("\nYou > ").strip()
        if question.casefold() in {"exit", "quit", "/exit", "/quit"}:
            return
        if not question:
            continue
        if len(question) > 2000:
            print("Please keep the question within 2000 characters.")
            continue
        start = perf_counter()
        try:
            result = ask_question(question, session)
        except BackendError as exc:
            print(f"Chat unavailable. {exc}")
            continue
        print("\nTutor >", result["answer"])
        if result.get("partial"):
            print("Partial answer. I could verify only part of the requested information.")
        for source in result["sources"]:
            name = source.get("doc_name") or source["doc_id"]
            if source["type"] == "pdf":
                location = f"page {source.get('page_no', '?')}"
            else:
                location = f"{timestamp(source['start_time'])} - {timestamp(source['end_time'])}"
            print(f"  {source['type']} | {name} | {location}")
        for warning in result.get("mapping_warnings", []):
            print(warning)
        print(f"Elapsed {perf_counter() - start:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=getenv("CHAT_SESSION_ID"))
    parser.add_argument(
        "--debug", action="store_true", help="Show stage timings, scores and abstention reasons"
    )
    args = parser.parse_args()
    if args.debug:
        logger = logging.getLogger("study_chat")
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.StreamHandler())
        logger.propagate = False
    try:
        session = (args.session or input("Session ID > ")).strip()
        if not session:
            parser.error("A session ID is required.")
        # The terminal client targets the corrected database only.
        config.TEXT_COLUMNS = dict(pdf="chunk_text", transcript="chunk_text")
        with get_connection() as conn:
            check_schema(inspect_schema(conn))
            if not conn.execute(
                "SELECT 1 FROM documents WHERE session_id = %s LIMIT 1", (session,)
            ).fetchone():
                parser.exit(1, "No documents for this session.\n")
        chat(session)
    except BackendError as exc:
        parser.exit(1, f"Database unavailable. {exc}\n")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
