"""Shared indexing/retrieval configuration without loading model libraries."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_environment() -> None:
    """Load project .env at runtime, preserving existing shell variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def get_model_name() -> str:
    """Return the configured embedding model name or local model path."""
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)


def get_storage_settings() -> tuple[Path, str]:
    """Return the absolute Chroma directory and collection name."""
    directory = Path(os.getenv("CHROMA_PERSIST_DIRECTORY", "chroma_db"))
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    return directory, os.getenv("CHROMA_COLLECTION", "phase1_documents")
