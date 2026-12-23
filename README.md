# Study Materials Chat

A grounded RAG chat application for study PDFs and transcript JSON files. The project retrieves relevant passages from PostgreSQL/pgvector, reranks them with a cross-encoder, asks a local Ollama model for cited explanations, and verifies every claim against the cited source passage.

The repository includes:

- A terminal chat client
- A FastAPI JSON API
- PostgreSQL/pgvector retrieval
- PDF and transcript source reconstruction
- Claim and citation validation
- Schema and source-mapping diagnostics
- A transaction-safe migration for the included December 22 database backup

## How it works

1. The question is encoded with `BAAI/bge-small-en-v1.5`.
2. The application searches PDF and transcript embeddings in PostgreSQL.
3. Eligible passages are reranked globally with `BAAI/bge-reranker-base`.
4. Ollama/Qwen receives the selected passages and produces citations.
5. The validator checks that each quote exists verbatim in its passage and that each generated claim is supported.
6. Unsupported or incomplete answers are marked ungrounded or partial rather than presented as verified facts.

Retrieval and chat operations are read-only in normal use. They do not migrate, ingest, or pull models.

## Requirements

- Windows with PowerShell
- Python 3.11 or 3.12
- PostgreSQL 18 with the `pgvector` extension
- Ollama with `qwen3.5:4b`
- About 8 GB RAM or more is recommended for the embedding and reranker models

Python dependencies are listed in `requirements.txt`.

## Quick start

Open the repository in VS Code or PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `DATABASE_URL` for your PostgreSQL database. Passwords containing reserved URI characters must be URL-encoded.

Example:

```dotenv
DATABASE_URL=postgresql://postgres:ENCODED_PASSWORD@localhost:5433/embedding_db
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3.5:4b
```

Environment variables in the shell override values loaded from `.env`.

## Start PostgreSQL

The included Docker Compose file starts PostgreSQL 18 with pgvector on port `5433`.

```powershell
$env:POSTGRES_PASSWORD = "choose-a-private-password"
docker compose up -d postgres
docker compose ps
```

Set the matching password in `.env`. For example:

```dotenv
DATABASE_URL=postgresql://postgres:choose-a-private-password@localhost:5433/embedding_db
```

Docker is optional if PostgreSQL is already installed locally.

## Start Ollama

Install Ollama, start the service, and pull the configured model:

```powershell
ollama serve
ollama pull qwen3.5:4b
ollama list
```

Keep Ollama running while using the terminal client or API.

The BGE embedding and reranker models are loaded through `sentence-transformers`. They load on first use and may download weights if they are not cached. To require cached-only model operation:

```powershell
$env:HF_HUB_OFFLINE = "1"
```

## Configure study sources

The application supports two ways to recover passage text:

### Text stored in the database

Set one or both text-column variables to a plain `text` column:

```dotenv
PDF_TEXT_COLUMN=chunk_text
TRANSCRIPT_TEXT_COLUMN=chunk_text
```

Leave a setting blank if passage text must be reconstructed from an original source file.

### Text reconstructed from source files

Place PDF and transcript JSON files under `sources/`, or set `SOURCE_ROOT` to another directory. `documents.source_path` must contain a safe relative path to the file.

- PDFs are read with PyMuPDF.
- Pages are split into 60-word windows with 20-word overlap.
- Short final windows are included when they contain at least 30 words.
- JSON transcripts accept a top-level array or an object containing a `chunks` array.
- Transcript items use `text`, `start`, and `end` values in seconds.
- `CHUNK_INDEX_BASE` must match ingestion: `1` for one-based indexes or `0` for zero-based indexes.

The included files produce 160 PDF references and 42 transcript segments.

## Call the chatbot from Python or Django

Keep `chatbot_service.py` alongside the existing `app/` package on the Python import path.
Install the project requirements and configure the embedding database and Ollama before
importing the service. For the repaired database, set both `PDF_TEXT_COLUMN` and
`TRANSCRIPT_TEXT_COLUMN` to `chunk_text`. Check that `DATABASE_URL` points to the
embedding database if Django already uses that variable. No FastAPI process is needed.

**Authorize the student for the lecture in Django first.** Pass the learning session
UUID from the authorized lecture. The function does not authenticate students or
read the terminal's default session. This synchronous call can take several seconds.

```python
from chatbot_service import BackendError, get_chatbot_response

# Local smoke test using the sample lecture. Replace this UUID for other lectures.
result = get_chatbot_response(
    question="What is force?",
    session_id="11111111-1111-4111-8111-111111111111",
)
print(result["answer"])
print(result["sources"])
```

- Pass a question of 1–2000 characters after trimming and a UUID object or UUID string.
- Invalid inputs raise `ValueError`. Map these to HTTP 400.
- Operational failures raise `BackendError`. Use `exc.status` and a generic public message.
- A successful call returns a dictionary. Show `answer` and the cited `sources`.
  Check `result.get("partial", False)` for incomplete coverage. A response with
  `grounded=False` is an abstention, including when the session has no matching evidence.
- Return only fields the student needs. Keep `retrieved_chunks`, `mapping_warnings`
  and internal scores server-side unless explicitly needed and authorized.

## Using the terminal chat

Verify the database and session, then start chat:

```powershell
.\.venv\Scripts\python.exe -m app.check --session SESSION001
.\.venv\Scripts\python.exe chatbot.py --session SESSION001
```

For a prompt for the session ID:

```powershell
.\.venv\Scripts\python.exe chatbot.py
```

Set `CHAT_SESSION_ID` in `.env` to make session selection automatic. Use `--debug` to display stage timings and retrieval decisions:

```powershell
.\.venv\Scripts\python.exe chatbot.py --session SESSION001 --debug
```

Type `/exit` to quit.

## Using the FastAPI service

Run the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`.

Send a chat request:

```powershell
$body = @{
    session_id = "SESSION001"
    question = "What is force?"
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/api/chat" `
    -ContentType "application/json" `
    -Body $body
```

Example response shape:

```json
{
  "answer": "A force is a push or a pull.",
  "sources": [
    {
      "type": "transcript",
      "doc_id": "2",
      "doc_name": "Lecture",
      "chunk_text": "A force is a push or a pull.",
      "similarity": 0.82,
      "reranker_score": 5.0,
      "start_time": 12.0,
      "end_time": 18.0
    }
  ],
  "grounded": true,
  "partial": null,
  "retrieved_chunks": []
}
```

`retrieved_chunks` contains selected passages in reranker order, including passages not used in the final answer. `mapping_warnings` identifies rows that could not be verified safely.

The API does not authenticate callers. Browser CORS is disabled. Keep the service private and authorize session access in a frontend or gateway before proxying requests.

## Diagnostics

Check schema, source mapping, and optional Ollama availability:

```powershell
.\.venv\Scripts\python.exe -m app.check --session SESSION001
.\.venv\Scripts\python.exe -m app.check --session SESSION001 --question "What is force?"
```

The sessionless check prints visible table columns and validates the configured Ollama model. The session audit verifies source resolution for the configured session.

Schema requirements:

- `documents`: `doc_id`, `session_id`; `doc_name` is optional and `source_path` is required for file reconstruction
- `pdf_embeddings`: `doc_id`, `chunk_index`, `page_no`, `embedding`
- `transcript_embeddings`: `doc_id`, `chunk_index`, `start_time`, `end_time`, `embedding`
- Embedding dimensions must be 384
- `emb_model`, when present, must match `EMBEDDING_MODEL`
- PDF and transcript embedding vectors must use the configured BGE model

## Restore and repair the included database backup

`embedding_db.backup` is the only bundled database archive. Keep a copy private and restore it into a new database; do not use it for an existing database.

### Docker or local PostgreSQL

Create a fresh database and restore the archive:

```powershell
createdb -h localhost -p 5433 -U postgres study_chat_copy
pg_restore `
    --no-owner `
    --no-privileges `
    --exit-on-error `
    --single-transaction `
    -d study_chat_copy `
    "C:\path\to\embedding_db.backup"
```

Set `DATABASE_URL` to the copy and set the text columns:

```dotenv
DATABASE_URL=postgresql://postgres:ENCODED_PASSWORD@localhost:5433/study_chat_copy
PDF_TEXT_COLUMN=chunk_text
TRANSCRIPT_TEXT_COLUMN=chunk_text
```

Find the session ID:

```powershell
psql -d study_chat_copy -c "SELECT doc_id, doc_name, session_id FROM public.documents ORDER BY doc_id"
```

The migration is specific to this dump and `sources/v1chap4.pdf`. It verifies PDF vectors, page mappings, transcript vector pairs, indexes, models, and source text before changing anything.

Run a dry run first:

```powershell
.\.venv\Scripts\python.exe -m app.migrate --session SESSION001
.\.venv\Scripts\python.exe -m app.check --session SESSION001
```

Dry runs roll back the transaction. Apply the repair only after the dry run succeeds:

```powershell
.\.venv\Scripts\python.exe -m app.migrate --session SESSION001 --apply
.\.venv\Scripts\python.exe -m app.check --session SESSION001
```

The migration fills 160 PDF rows and 47 transcript rows. Do not run `migrations/fill_text.sql` manually; it requires a temporary table created by `app.migrate`.

For rollback after an applied migration, restore the original backup into another fresh database or switch `DATABASE_URL` back to an untouched copy. Never commit database dumps or `.env`.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `DATABASE_URL` | required | PostgreSQL connection URL |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Local generation and verification model |
| `LLM_TIMEOUT` | `120` | Ollama read timeout in seconds |
| `LLM_TEMPERATURE` | `0.1` | Generation temperature |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Query embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder reranker |
| `SIMILARITY_THRESHOLD` | `0.5` | Minimum cosine similarity |
| `TOP_K_PDF` | `10` | PDF candidates per question |
| `TOP_K_TRANSCRIPT` | `10` | Transcript candidates per question |
| `FINAL_TOP_K` | `5` | Maximum globally reranked passages |
| `CHUNK_INDEX_BASE` | `1` | Source chunk index base |
| `SOURCE_ROOT` | bundled `sources/` | Root for PDF and JSON paths |
| `PDF_TEXT_COLUMN` | blank | Optional PDF text column |
| `TRANSCRIPT_TEXT_COLUMN` | blank | Optional transcript text column |
| `CHAT_SESSION_ID` | blank | Default terminal session |

Keep `EMBEDDING_MODEL` and `CHUNK_INDEX_BASE` consistent with the way the stored embeddings were created. Restart the API after changing configuration.

## Tests

Run the normal test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite uses mocked Ollama and BGE/reranker calls, generated source files, and FastAPI `TestClient`.

An optional PostgreSQL test runs only when `pgserver` is installed:

```powershell
.\.venv\Scripts\python.exe -m pip install pgserver==0.1.4
.\.venv\Scripts\python.exe -m pytest -q
```

The test creates an isolated temporary pgvector database. It does not connect to `DATABASE_URL` or modify your configured database.

## Repository layout

| Path | Purpose |
|---|---|
| `chatbot_service.py` | Public Python function for website integration |
| `chatbot.py` | Terminal chat client |
| `app/main.py` | FastAPI application |
| `app/routes/chat.py` | `/api/chat` endpoint |
| `app/services/rag.py` | Retrieval, reranking, generation, and validation pipeline |
| `app/services/retrieval.py` | pgvector search |
| `app/services/source_text.py` | PDF/JSON source reconstruction |
| `app/services/llm.py` | Ollama structured generation and verification |
| `app/services/answer_validator.py` | Citation and claim validation |
| `app/database/postgres.py` | PostgreSQL connection and schema checks |
| `app/check.py` | Read-only diagnostics |
| `app/migrate.py` | One-time included-backup repair |
| `sources/` | Bundled PDF and transcript JSON |
| `tests/` | Unit, API, source, and optional PostgreSQL tests |

## Limitations

- Grounding prevents unsupported claims, but model verification can still make mistakes.
- Reranking and abstention depend on source quality and retrieval thresholds.
- A dump or source file must match the embeddings used to create it.
- Scanned PDFs require extractable text.
- The API is not an authentication system.
