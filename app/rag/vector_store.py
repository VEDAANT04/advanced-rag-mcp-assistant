"""Persist explicit vectors, text and provenance in a local Chroma collection."""

from hashlib import sha256

import chromadb
from chromadb.errors import NotFoundError
from langchain_core.documents import Document


def get_chroma_client(persist_directory: str) -> chromadb.ClientAPI:
    """Open a persistent local Chroma client for indexing or retrieval."""
    return chromadb.PersistentClient(path=persist_directory)


def indexed_document_chunks(document_id: str, persist_directory: str,
                            collection_name: str, model_name: str) -> int:
    """Return stored chunk count for a complete document, or zero if absent/partial.

    Legacy records lack expected_chunks and are treated as already indexed.
    New partial batch writes can be retried instead of being mistaken for completion.
    """
    client = get_chroma_client(persist_directory)
    try:
        collection = client.get_collection(collection_name, embedding_function=None)
    except NotFoundError:
        return 0
    if (collection.metadata or {}).get('embedding_model') != model_name:
        raise ValueError('Collection uses another embedding model. Choose a new collection.')
    records = collection.get(where={'document_id': document_id}, include=['metadatas'])
    metadata = records['metadatas'] or []
    if not metadata:
        return 0
    expected = {item.get('expected_chunks', len(metadata)) for item in metadata}
    return len(metadata) if expected == {len(metadata)} else 0


def store_chunks(
    chunks: list[Document], vectors: list[list[float]], persist_directory: str,
    collection_name: str, model_name: str,
) -> int:
    """Upsert chunks in batches using content identity, never filename identity.

    Reindexing identical input is idempotent. Changed PDFs/configurations may
    leave earlier chunks; use a new collection for a fresh indexing experiment.
    """
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("Provide a nonempty chunk list with one vector per chunk.")
    client = get_chroma_client(persist_directory)
    collection = client.get_or_create_collection(
        name=collection_name, embedding_function=None,
        metadata={"embedding_model": model_name},
    )
    if (collection.metadata or {}).get("embedding_model") != model_name:
        raise ValueError("Collection uses another embedding model. Choose a new collection.")
    batch_size = min(128, client.get_max_batch_size())
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        ids = []
        for chunk in batch:
            identity = "|".join(str(value) for value in (
                chunk.metadata["document_id"],
                chunk.metadata["page_number"], chunk.metadata["start_index"],
                chunk.metadata["chunk_index"], chunk.page_content,
            ))
            ids.append(sha256(identity.encode("utf-8")).hexdigest())
        collection.upsert(
            ids=ids, documents=[chunk.page_content for chunk in batch],
            metadatas=[{**chunk.metadata, 'expected_chunks': len(chunks)} for chunk in batch],
            embeddings=vectors[start:start + batch_size],
        )
    return len(chunks)
