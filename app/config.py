"""DocuAgent AI — configuration.

Every setting comes from an environment variable, so the same code runs
on a laptop, in Docker, and on a server. No secrets are ever stored in
code. Each value is read lazily (a function call), so tests can point
the app at a temporary data directory by setting env vars first.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load a local .env file (gitignored) so secrets never live in code.
# load_dotenv() does not override variables already set in the terminal.
load_dotenv()


def project_root() -> Path:
    """Folder that contains this package's parent (the project root)."""
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Where uploaded documents and the SQLite database live."""
    raw = os.environ.get("DOCUAGENT_DATA_DIR")
    if raw:
        return Path(raw)
    return project_root() / "data"


def documents_dir() -> Path:
    return data_dir() / "documents"


def db_path() -> Path:
    raw = os.environ.get("DOCUAGENT_DB_PATH")
    if raw:
        return Path(raw)
    return data_dir() / "docuagent.db"


def samples_dir() -> Path:
    return project_root() / "docs-samples"


def ollama_base_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


def ollama_model() -> str:
    return os.environ.get("OLLAMA_MODEL", "llama3.1")


def openai_api_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY") or None


def openai_model() -> str:
    return os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def openai_base_url() -> str:
    """Base URL for the OpenAI-compatible chat API.

    Default is api.openai.com. Point it at Gemini's free tier with
    OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
    and OPENAI_MODEL=gemini-2.5-flash (free key from AI Studio).
    """
    return os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    )


def llm_timeout_seconds() -> float:
    try:
        return float(os.environ.get("DOCUAGENT_LLM_TIMEOUT", "30"))
    except ValueError:
        return 30.0


def use_fake_embeddings() -> bool:
    """Test switch: deterministic hash embeddings instead of the real model.

    Set DOCUAGENT_FAKE_EMBEDDINGS=1 in tests so the suite never downloads
    or loads the sentence-transformers model.
    """
    return os.environ.get("DOCUAGENT_FAKE_EMBEDDINGS") == "1"


def embedding_model_name() -> str:
    return os.environ.get(
        "DOCUAGENT_EMBEDDING_MODEL", "all-MiniLM-L6-v2"
    )


def max_upload_bytes() -> int:
    return 10 * 1024 * 1024  # 10 MB
