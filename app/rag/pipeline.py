"""Command-line PDF indexing entry point."""

import argparse
import os
from pathlib import Path
from typing import TypedDict

from app.rag.chunking import chunk_pages
from app.rag.config import get_model_name, get_storage_settings, load_environment
from app.rag.ingestion import load_pdf


class IndexResult(TypedDict):
    """Index status plus compatible page/chunk counts and logical identity."""

    pages: int
    chunks: int
    status: str
    document_id: str


def index_pdf(path: str | Path) -> IndexResult:
    """Load configuration and index one PDF; return page and chunk counts."""
    load_environment()
    pages = load_pdf(path)
    from app.rag.vector_store import indexed_document_chunks, store_chunks

    document_id = str(pages[0].metadata['document_id'])
    directory, collection_name = get_storage_settings()
    model_name = get_model_name()
    existing = indexed_document_chunks(document_id, str(directory), collection_name, model_name)
    if existing:
        return IndexResult(pages=len(pages), chunks=existing, status='already_indexed', document_id=document_id)
    try:
        chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "100"))
    except ValueError as exc:
        raise ValueError("CHUNK_SIZE and CHUNK_OVERLAP must be integers.") from exc
    chunks = chunk_pages(pages, chunk_size, chunk_overlap)

    # Import model/database libraries only when indexing is requested.
    from app.rag.embeddings import create_embedder, embed_texts

    model = create_embedder(model_name)
    vectors = embed_texts(model, [chunk.page_content for chunk in chunks])
    count = store_chunks(
        chunks, vectors, str(directory),
        collection_name, model_name,
    )
    return IndexResult(pages=len(pages), chunks=count, status='indexed', document_id=document_id)


def main() -> None:
    """Parse a PDF path and print an indexing summary without configuration values."""
    parser = argparse.ArgumentParser(description="Index a text-based PDF locally.")
    parser.add_argument("pdf", type=Path, help="Path to a PDF document")
    args = parser.parse_args()
    try:
        result = index_pdf(args.pdf)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Indexing failed: {exc}\n")
    print(f"{result['status']}: {result['pages']} nonempty pages, {result['chunks']} chunks.")


if __name__ == "__main__":
    main()
