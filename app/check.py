"""Read-only diagnostics. Print schema metadata only, never DSNs or source text."""
import argparse
import requests
from app import config
from app.database.postgres import get_connection, inspect_schema, check_schema, BackendError
from app.services.rag import ask_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session")
    parser.add_argument("--question")
    args = parser.parse_args()
    if bool(args.session) != bool(args.question):
        parser.error("Provide both --session and --question.")
    ok = True
    try:
        with get_connection() as conn:
            schema = inspect_schema(conn)
            for table, columns in schema.items():
                print(table, columns)
            check_schema(schema)
            print("PostgreSQL schema check passed.")
    except BackendError as error:
        print(error)
        ok = False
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
            print("Grounded:", result["grounded"], "Sources:", result["sources"])
            ok = result["grounded"]
        except BackendError as error:
            print(error)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
