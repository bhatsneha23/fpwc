"""Compare two documents within one session for offline diagnostics."""
import argparse
from app.database.postgres import get_connection, check_schema, inspect_schema


def compare_embeddings(session, pdf, transcript):
    with get_connection() as conn:
        check_schema(inspect_schema(conn))
        return conn.execute("""
            SELECT DISTINCT ON (t.chunk_index) t.chunk_index, p.chunk_index,
                   1 - (t.embedding <=> p.embedding) AS similarity
            FROM transcript_embeddings t CROSS JOIN pdf_embeddings p
            WHERE t.doc_id = %s AND p.doc_id = %s
              AND (SELECT count(*) FROM documents WHERE doc_id IN (t.doc_id,p.doc_id)) = 2
              AND (SELECT count(*) FROM documents WHERE doc_id IN (t.doc_id,p.doc_id)
                   AND session_id = %s) = 2
            ORDER BY t.chunk_index, similarity DESC
        """, (transcript, pdf, session)).fetchall()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("session", "pdf", "transcript"):
        parser.add_argument(name)
    for row in compare_embeddings(**vars(parser.parse_args())):
        print(row)
