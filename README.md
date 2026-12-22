# Study materials chat

FastAPI reads existing pgvector rows in a read-only repeatable-read transaction. It embeds each question with normalized BAAI/bge-small-en-v1.5, checks 384 finite dimensions, searches each table by cosine similarity (default minimum 0.5, ten per table), resolves text and reranks the combined list with BAAI/bge-reranker-base (five results). The reranker selects up to five distinct passages globally, breaking score ties by similarity. Qwen receives passage text, type and ID. Each proposed explanation must cite a verbatim quote. The server checks the ID, quote and numbers, then asks Qwen in a separate call to verify every claim against its passage. Unsupported answers abstain. This review can still make mistakes. Chat requests never perform migration, ingestion or model pulls.

Open this repository folder directly in VS Code with `code .`. Keep your private `.env` beside `chatbot.py`. Run `python chatbot.py --debug` from this folder after setup.

## Follow a question through the code

| Step | File | Role |
|---|---|---|
| 1 | [chatbot.py](chatbot.py) | Reads your question and displays the answer and citations |
| 2 | [config.py](app/config.py) | Loads session, database and model settings |
| 3 | [rag.py](app/services/rag.py) | Coordinates retrieval, generation and validation |
| 4 | [embeddings.py](app/services/embeddings.py) | Encodes the question with BGE |
| 5 | [postgres.py](app/database/postgres.py) and [retrieval.py](app/services/retrieval.py) | Search the session's PDF and video embeddings |
| 6 | [source_text.py](app/services/source_text.py) | Resolves chunk text and source locations |
| 7 | [reranker.py](app/services/reranker.py) | Selects up to five passages across both sources |
| 8 | [system_prompt.py](app/prompts/system_prompt.py) and [llm.py](app/services/llm.py) | Send the passages to Qwen through Ollama |
| 9 | [answer_validator.py](app/services/answer_validator.py) | Checks each claim and keeps its evidence |

## Terminal chat using the December 22 backup

Use a fresh database on PostgreSQL 18 with pgvector installed. Keep the original backup private and unchanged. Only restore archives you trust. The following PowerShell commands assume PostgreSQL tools on PATH, a local server on port 5433 and a user with database creation and extension privileges. Adjust the connection settings and backup path. Stop if a command fails.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:PGHOST = "localhost"
$env:PGPORT = "5433"
$env:PGUSER = "postgres"
createdb study_chat_copy
if ($LASTEXITCODE) { throw "Use a fresh database name" }
pg_restore --no-owner --no-privileges --exit-on-error --single-transaction -d study_chat_copy "$HOME\Downloads\embedding_db_2026-12-22.backup"
if ($LASTEXITCODE) { throw "Restore failed" }
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set DATABASE_URL to the **new copy**, for example `postgresql://postgres:ENCODED_PASSWORD@localhost:5433/study_chat_copy`. An existing environment variable overrides .env. Set both PDF_TEXT_COLUMN and TRANSCRIPT_TEXT_COLUMN to `chunk_text`. To find the session UUID, run the following.

```powershell
psql -d study_chat_copy -c "SELECT doc_id, doc_name, session_id FROM public.documents ORDER BY doc_id"
$sid = Read-Host "Session UUID shared by documents 1 and 2"
& $py -m app.migrate --session $sid
if ($LASTEXITCODE) { throw "Dry run failed" }
& $py -m app.migrate --session $sid --apply
if ($LASTEXITCODE) { throw "Correction failed" }
& $py -m app.check --session $sid
if ($LASTEXITCODE) { throw "Audit failed" }
pg_dump -Fc -d study_chat_copy -f "$HOME\Downloads\study_chat_corrected.backup"
ollama list
& $py chatbot.py --session $sid
```

Start Ollama separately with `ollama serve` if necessary. The local installation needs qwen3.5:4b. The BGE models load on the first question. Try “What is force?” and “What is photosynthesis?” to check citations and abstention. Enter /exit to finish. Subsequent runs only need `python chatbot.py` in the activated environment. It prompts for the session unless CHAT_SESSION_ID or --session is supplied. Each question is independent. Chat connections are read-only. No Django or FastAPI process is needed.

### Migration checks and rollback

The migration is specific to this dump. It temporarily locks the three tables and requires permission to alter pdf_embeddings. The default run performs the whole transaction and rolls back. Only --apply commits. Do not execute migrations/fill_text.sql separately. It depends on the verified temporary table created by app.migrate.

* Document 1 gets a new chunk_text column on its PDF table. All 160 indexes, page numbers, models, ordered vector fingerprint and reconstructed windows must match the inspected inputs. Extraction was tested with PyMuPDF 1.28.2. The dump has no original PDF text, so exact wording at ingestion cannot be independently proven from vectors.
* Document 2 gets the text and original chunk IDs of document 3 only when all 47 pairs match on vector, index, model and both endpoints (1 ms tolerance). Document 3 stays unassigned and outside retrieval. The 42-segment JSON is not used for these rows.
* The migration rejects conflicting non-null values and rolls back on failure. A repeat run should fill zero rows. Expect 160/160 PDF and 47/47 transcript rows from app.check. For rollback after commit, switch DATABASE_URL back to the untouched database and revert the text column settings, or restore the original backup into another fresh database. Never commit dumps or .env.

## Optional FastAPI service on Windows

Extract the ZIP into a new directory and open PowerShell there. Use Python 3.11 or 3.12.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
ollama list
.\.venv\Scripts\python.exe -m app.check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Keep your original .env private. Set DATABASE_URL to your existing database URI or use your existing environment variable, which takes precedence. Use embedding_db and your existing credentials. URL-encode special characters in URI passwords. Leave the local Ollama server running with qwen3.5:4b installed. Start it with `ollama serve` in another terminal if needed. Use a recent Ollama with JSON schema and think support. BGE and the cross-encoder load on first use through sentence-transformers and may download weights if uncached. For cached-only operation use `$env:HF_HUB_OFFLINE='1'` before launch.

### Verify the source mapping before serving students

Run app.check to see visible column names and types and confirm the installed Ollama tag. It checks both services independently. It does not infer chunking or verify model weights. Use `python -m app.check --session SESSION001` with your session ID for a read-only audit without Ollama. It checks all visible rows for the configured model and session, including rows below the similarity threshold. It exits nonzero for missing source types or unresolved rows. The API still uses verified candidates and reports mismatches in mapping_warnings. Count differences alone cannot establish alignment.

* documents needs doc_id and session_id, plus doc_name for named citations. Each embedding table needs doc_id, chunk_index and embedding (vector(384) preferred). PDF requires page_no, transcript requires start_time and end_time (seconds or intervals). File reconstruction requires locations. An unconstrained vector column must contain only compatible dimensions. If emb_model exists, its value must match the configured BGE identifier. When embedding rows carry session_id it must agree with documents. Otherwise ambiguous document IDs across sessions are excluded.
* If an embedding table stores original chunk text directly, set PDF_TEXT_COLUMN or TRANSCRIPT_TEXT_COLUMN to its confirmed plain text column name. Each setting applies independently. Never select a vector or metadata column as evidence.
* Otherwise documents.source_path must locate the original .pdf or .json under SOURCE_ROOT. SOURCE_ROOT defaults to the bundled sources directory. Relative paths resolve under it. JSON accepts a top-level array or a chunks array of objects with text, start and end in seconds. The inherited reader cleans whitespace and sound tags, preserves transcript indices across empty segments and uses one-based PDF pages, 60-word windows with 20-word overlap and a minimum 30-word trailing window on long pages. CHUNK_INDEX_BASE defaults to 1. Set 0 only if verified. Confirm that ingestion used the same order and segmentation against known chunks. The supplied files yield 160 PDF windows and 42 transcript segments. Transcript indexes must also match a unique start/end pair within 1 ms. No offset is inferred. Check the original ingestion files if the database contains additional rows. Changed text on the same page can escape detection. Scanned PDFs need existing extracted text. If text lives in separate tables or paths point to video files, the mapping needs adaptation before use.
* See .env.example for retrieval limits, Ollama URL, model, temperature, read timeout in seconds and reranker. Restart after changes. Keep EMBEDDING_MODEL fixed for this index.

## API and live checks

In another PowerShell terminal in the same directory, replace SESSION001 and the example question with known material. The first command exercises real retrieval and reports source metadata. The second calls the HTTP endpoint.

```powershell
.\.venv\Scripts\python.exe -m app.check --session SESSION001 --question "What is force?"
function Ask-StudyChat([string]$SessionId, [string]$Question) {
    $body = @{session_id=$SessionId; question=$Question} | ConvertTo-Json
    Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/chat -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 5
}
Ask-StudyChat SESSION001 'What is force?'
Ask-StudyChat SESSION001 'What will the weather be tomorrow?'
```

POST /api/chat accepts JSON such as
```json
{"session_id":"SESSION001","question":"What is force?"}
```
The response retains `answer`, `grounded` and `sources` (only cited passages). A partial answer carries `partial: true` when claims were filtered or the verifier reports missing coverage. Each claim is checked against its own passage in one batched review. Run `python chatbot.py --debug` for individual decisions and stage timings. When evidence is available, `retrieved_chunks` lists the selected passages in reranker order, including uncited ones. Each contains type, doc_id, doc_name when available, page_no or start_time/end_time, chunk_text, similarity and reranker_score. Optional mapping_warnings list excluded rows without exposing paths.

Verify PDF-only, transcript-only and combined questions against the originals. Repeat with another authorized session. Unsupported questions and absent sessions should yield HTTP 200 with grounded false and empty sources. Check /docs for the schema. Invalid input returns 422, a failed upstream response 502, unavailable dependencies 503, and Ollama timeout 504.

Django should authorize the session server-side before forwarding the request over a private connection. The API does not authenticate callers. Keep it private. Browser CORS is disabled. Render output as plain text. The similarity threshold controls candidate eligibility. Tune it using known questions. Model review is probabilistic and the quote and number checks can reject valid paraphrases.

## Test scope

The regular suite uses generated files, mocked model calls and FastAPI TestClient. The extra isolated PostgreSQL test automatically runs if pgserver is installed (tested on Linux with pgserver==0.1.4). It creates a disposable database in a new temporary directory, independent of DATABASE_URL. Run as a non-root user on a supported platform with python -m pip install pgserver==0.1.4 then python -m pytest -q. No change to your existing database is required.
