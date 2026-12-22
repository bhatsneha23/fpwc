# Study chatbot

Run `python chatbot.py --debug` here or in the repository root. The two launch commands use the same code. For VS Code, open [study-chat.code-workspace](../study-chat.code-workspace) from the repository root. Select the Python interpreter from your existing virtual environment.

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

## Setup and maintenance

- [Requirements](requirements.txt) and [configuration template](.env.example). Keep your existing private .env at the repository root. A .env in this folder takes precedence over that file.
- [Docker Compose](../docker-compose.yml) stays at the repository root to preserve the existing Compose project and database volume.
- [Study materials](sources/), [migration runner](app/migrate.py), [SQL](migrations/) and [database checks](app/check.py) support setup and verification.
- [Tests](tests/) and [embedding comparison](compare_embeddings.py) help diagnose issues.
- [FastAPI](app/main.py) and [chat route](app/routes/chat.py) provide the optional web API.

See the [setup instructions](../README.md). PostgreSQL data, Ollama models, Python packages and credentials stay on your computer.
