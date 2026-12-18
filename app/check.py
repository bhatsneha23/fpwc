"""Read-only diagnostics. Print schema metadata only, never DSNs or source text."""

import argparse

import requests

from app import config
from app.database.postgres import (
    BackendError,
    check_schema,
    get_connection,
    inspect_schema,
)
from app.services.rag import ask_question
from app.services.retrieval import search
from app.services.source_text import resolve_sources


def audit(conn, schema, session):
    ok = True
    for kind in ("pdf", "transcript"):
        rows = search(conn, schema, kind, None, session, None)
        warnings = []
        valid = resolve_sources(rows, warnings)
        print(f"{kind}: {len(valid)}/{len(rows)} rows resolved")
        for warning in warnings:
            print(warning)
        if not rows or warnings:
            ok = False
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session")
    parser.add_argument("--question")
    args = parser.parse_args()
    if args.question and not args.session:
        parser.error("Provide both --session and --question.")
    ok = True
    try:
        with get_connection() as conn:
            schema = inspect_schema(conn)
            for table, columns in schema.items():
                print(table, columns)
            check_schema(schema)
            print("PostgreSQL schema check passed.")
            if args.session:
                ok = audit(conn, schema, args.session)
    except BackendError as error:
        print(error)
        ok = False
    if args.session and not args.question:
        return 0 if ok else 1
    try:
        response = requests.get(config.OLLAMA_BASE_URL + "/api/tags", timeout=5)
        response.raise_for_status()
        if config.OLLAMA_MODEL not in [m["name"] for m in response.json()["models"]]:
            print("Configured model missing. Check ollama list.")
            ok = False
        else:
            print("Configured Ollama model found.")
    except (requests.RequestException, KeyError, ValueError, TypeError):
        print("Cannot check Ollama. Check OLLAMA_BASE_URL and service.")
        ok = False
    if ok and args.session:
        try:
            result = ask_question(args.question, args.session)
            print("Grounded:", result["grounded"], "Sources:", len(result["sources"]))
            ok = result["grounded"]
        except BackendError as error:
            print(error)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
