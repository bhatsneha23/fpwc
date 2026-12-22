from os import getenv
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
# Existing checkouts keep their private configuration beside the root launcher.
load_dotenv(PROJECT / ".env" if (PROJECT / ".env").is_file() else PROJECT.parent / ".env")
DATABASE_URL = getenv("DATABASE_URL")
OLLAMA_BASE_URL = getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = getenv("OLLAMA_MODEL", "qwen3.5:4b")
LLM_TIMEOUT = float(getenv("LLM_TIMEOUT", "120"))
LLM_TEMPERATURE = float(getenv("LLM_TEMPERATURE", "0.1"))
BGE = "BAAI/bge-small-en-v1.5"
EMBEDDING_MODEL = getenv("EMBEDDING_MODEL", BGE)
RERANKER_MODEL = getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
SIMILARITY_THRESHOLD = float(getenv("SIMILARITY_THRESHOLD", "0.5"))
TOP_K_PDF = int(getenv("TOP_K_PDF", "10"))
TOP_K_TRANSCRIPT = int(getenv("TOP_K_TRANSCRIPT", "10"))
FINAL_TOP_K = int(getenv("FINAL_TOP_K", "5"))
CHUNK_INDEX_BASE = int(getenv("CHUNK_INDEX_BASE", "1"))
SOURCE_ROOT = getenv("SOURCE_ROOT") or Path(__file__).resolve().parents[1] / "sources"
TEXT_COLUMNS = {k: getenv(k.upper() + "_TEXT_COLUMN") for k in ("pdf", "transcript")}
if EMBEDDING_MODEL != BGE or CHUNK_INDEX_BASE not in (0, 1):
    raise ValueError("Check embedding model and chunk index base")
if not (
    0 <= SIMILARITY_THRESHOLD <= 1
    and 0 < LLM_TIMEOUT <= 900
    and 0 <= LLM_TEMPERATURE <= 2
    and all(1 <= k <= 100 for k in (TOP_K_PDF, TOP_K_TRANSCRIPT, FINAL_TOP_K))
):
    raise ValueError("Invalid retrieval or generation settings")
