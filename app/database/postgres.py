from contextlib import contextmanager
import psycopg
from pgvector.psycopg import register_vector
from app import config


class BackendError(Exception):
    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


@contextmanager
def get_connection():
    if not config.DATABASE_URL:
        raise BackendError("Set DATABASE_URL.")
    try:
        with psycopg.connect(config.DATABASE_URL, connect_timeout=5,
                             options="-c default_transaction_read_only=on -c statement_timeout=15000") as conn:
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            register_vector(conn)
            yield conn
    except (psycopg.Error, ValueError):
        raise BackendError("Check PostgreSQL, pgvector and session ID format.") from None


def inspect_schema(conn):
    schema = {}
    for name in ("documents", "pdf_embeddings", "transcript_embeddings"):
        schema[name] = dict(conn.execute("""
            SELECT attname, format_type(atttypid, atttypmod)
            FROM pg_attribute WHERE attrelid = to_regclass(%s)
            AND attnum > 0 AND NOT attisdropped
        """, (name,)).fetchall())
    return schema


def check_schema(schema):
    required = {"documents": {"doc_id", "session_id"}}
    for kind, locations in (("pdf", {"page_no"}), ("transcript", {"start_time", "end_time"})):
        table = kind + "_embeddings"
        required[table] = {"doc_id", "chunk_index", "embedding"} | locations
        column = config.TEXT_COLUMNS[kind]
        if column:
            required[table].add(column)
        else:
            required["documents"].add("source_path")
    for table, fields in required.items():
        missing = fields - schema[table].keys()
        if missing:
            raise BackendError(f"Check {table} columns: {', '.join(sorted(missing))}")
        if table != "documents" and schema[table]["embedding"] not in ("vector(384)", "vector"):
            raise BackendError(f"Expected 384-dimensional vectors in {table}.")
