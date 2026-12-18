# Study materials chat

FastAPI reads existing pgvector rows in a read-only repeatable-read transaction. It embeds each question with normalized BAAI/bge-small-en-v1.5, checks 384 finite dimensions, searches each table by cosine similarity (default minimum 0.5, ten per table), resolves text and reranks the combined list with BAAI/bge-reranker-base (five results). Qwen selects up to three complete sentences through Ollama structured JSON. The validator checks exact sentences and evidence IDs, then builds the answer and references from the cited passages. No ingestion, training, schema migration or Ollama pull is performed.

## Windows PowerShell

Extract the ZIP into a new directory and open PowerShell there. Use Python 3.11 or 3.12.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
notepad .env
ollama list
.\.venv\Scripts\python.exe -m app.check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Keep your original .env private. Copy only its existing DATABASE_URL value into the supplied blank field or use your existing environment variable, which takes precedence. Use embedding_db and your existing credentials. URL-encode special characters in URI passwords. Leave the local Ollama server running with qwen3.5:4b installed. Start it with `ollama serve` in another terminal if needed. Use a recent Ollama with JSON schema and think support. BGE and the cross-encoder load on first use through sentence-transformers and may download weights if uncached. For cached-only operation use `$env:HF_HUB_OFFLINE='1'` before launch.

### Verify the source mapping before serving students

Run app.check to see visible column names and types and confirm the installed Ollama tag. It checks both services independently. It does not infer chunking or verify model weights. No original DDL or study files were supplied.

* documents needs doc_id and session_id. Each embedding table needs doc_id, chunk_index and embedding (vector(384) preferred). PDF requires page_no, transcript requires start_time and end_time (seconds or intervals). Nullable locations are omitted when unavailable. An unconstrained vector column must contain only compatible dimensions. If emb_model exists, its value must match the configured BGE identifier. When embedding rows carry session_id it must agree with documents. Otherwise ambiguous document IDs across sessions are excluded.
* If an embedding table stores original chunk text directly, set PDF_TEXT_COLUMN or TRANSCRIPT_TEXT_COLUMN to its confirmed plain text column name. Each setting applies independently. Never select a vector or metadata column as evidence.
* Otherwise documents.source_path must locate the original .pdf or .json under SOURCE_ROOT. Set SOURCE_ROOT to the absolute trusted directory containing the materials. Relative paths resolve under it. JSON must be an array of objects with text, start and end in seconds. The inherited reader cleans whitespace and sound tags, skips empty segments and uses one-based PDF pages, 60-word windows with 20-word overlap and a minimum 30-word trailing window on long pages. CHUNK_INDEX_BASE defaults to 1. Set 0 only if verified. Confirm that ingestion used the same order and segmentation against known chunks. Page/time mismatches fail closed. Changed text on the same page can escape detection. Scanned PDFs need existing extracted text. If text lives in separate tables or paths point to video files, the mapping needs adaptation before use.
* See .env.example for retrieval limits, Ollama URL, model, temperature, read timeout in seconds and reranker. Restart after changes. Keep EMBEDDING_MODEL fixed for this index.

## API and live checks

In another PowerShell terminal in the same directory, replace SESSION001 and the example question with known material. The first command exercises real retrieval and reports source metadata. The second calls the HTTP endpoint.

```powershell
.\.venv\Scripts\python.exe -m app.check --session SESSION001 --question "What is blockchain?"
function Ask-StudyChat([string]$SessionId, [string]$Question) {
    $body = @{session_id=$SessionId; question=$Question} | ConvertTo-Json
    Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/chat -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 5
}
Ask-StudyChat SESSION001 'What is blockchain?'
Ask-StudyChat SESSION001 'What will the weather be tomorrow?'
```

POST /api/chat accepts JSON such as
```json
{"session_id":"SESSION001","question":"What is blockchain?"}
```
Illustrative response when both passages are selected
```json
{"answer":"Blockchain connects blocks. Blockchain is a distributed ledger.","sources":[{"type":"transcript","doc_id":"2","start_time":4,"end_time":9},{"type":"pdf","doc_id":"1","page_no":1}],"grounded":true}
```

Verify PDF-only, transcript-only and combined questions against the originals. Repeat with another authorized session. Unsupported questions and absent sessions should yield HTTP 200 with grounded false and empty sources. Check /docs for the schema. Invalid input returns 422, a failed upstream response 502, unavailable dependencies or mismatched sources 503, and Ollama timeout 504.

Django should authorize the session server-side before forwarding the request over a private connection. The API does not authenticate callers. Keep it private. Browser CORS is disabled. Render output as plain text. The English token overlap check and 10,000-character evidence budget can miss synonyms or long passages. Exact quotes prevent novel wording but cannot guarantee relevance, completeness or truth. Test thresholds on your materials before deployment.

## Test scope

The regular suite uses generated files, mocked model calls and FastAPI TestClient. The extra isolated PostgreSQL test automatically runs if pgserver is installed (tested on Linux with pgserver==0.1.4). It creates a disposable database in a new temporary directory, independent of DATABASE_URL. Run as a non-root user on a supported platform with python -m pip install pgserver==0.1.4 then python -m pytest -q. No change to your existing database is required.
