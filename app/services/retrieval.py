from psycopg import sql
from psycopg.rows import dict_row

from app import config
from app.database.postgres import check_schema, get_connection, inspect_schema
from app.services.embeddings import checked_vector


def search(conn, schema, kind, vector, session, limit):
    table = kind + "_embeddings"
    fields = ("page_no",) if kind == "pdf" else ("start_time", "end_time")
    column = config.TEXT_COLUMNS[kind]
    source = (
        sql.SQL("e.{} AS text").format(sql.Identifier(column)) if column else sql.SQL("d.source_path")
    )
    name = sql.SQL("d.doc_name") if "doc_name" in schema["documents"] else sql.SQL("NULL AS doc_name")
    conditions = []
    params = [session]
    if "session_id" in schema[table]:
        conditions.append(sql.SQL("AND e.session_id = d.session_id"))
    else:
        # A reused ID without an embedding-side session key is ambiguous.
        conditions.append(
            sql.SQL("""AND NOT EXISTS (
            SELECT 1 FROM documents other WHERE other.doc_id = d.doc_id
            AND other.session_id IS DISTINCT FROM d.session_id)""")
        )
    if "emb_model" in schema[table]:
        conditions.append(sql.SQL("AND e.emb_model = %s"))
        params.append(config.EMBEDDING_MODEL)
    # A metadata-only audit shares the same session and model filters.
    projection = sql.SQL("NULL AS similarity")
    suffix = sql.SQL("ORDER BY e.doc_id, e.chunk_index")
    if vector is not None:
        projection = sql.SQL("1 - (e.embedding <=> %s::vector) AS similarity")
        suffix = sql.SQL("""
            AND 1 - (e.embedding <=> %s::vector) BETWEEN %s AND 1
            ORDER BY e.embedding <=> %s::vector LIMIT %s
        """)
        params = [vector, *params, vector, config.SIMILARITY_THRESHOLD, vector, limit]
    query = sql.SQL("""
        SELECT e.doc_id, {name}, e.chunk_index, {fields}, {source}, {projection}
        FROM {table} e JOIN documents d ON d.doc_id = e.doc_id
        WHERE d.session_id = %s {filters} {suffix}
    """).format(
        fields=sql.SQL(", ").join(sql.Identifier("e", f) for f in fields),
        source=source,
        name=name,
        table=sql.Identifier(table),
        filters=sql.SQL(" ").join(conditions),
        projection=projection,
        suffix=suffix,
    )
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(query, params)
        return [dict(row, type=kind) for row in cur.fetchall()]


def retrieve(vector, session):
    vector = checked_vector(vector)
    with get_connection() as conn:
        schema = inspect_schema(conn)
        check_schema(schema)
        rows = search(conn, schema, "pdf", vector, session, config.TOP_K_PDF) + search(
            conn, schema, "transcript", vector, session, config.TOP_K_TRANSCRIPT
        )
    return sorted(rows, key=lambda row: row["similarity"], reverse=True)
