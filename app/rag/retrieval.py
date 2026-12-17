"""Search locally indexed PDF passages without generating an answer."""

import argparse
from typing import TypedDict

from chromadb.errors import ChromaError, NotFoundError
from sentence_transformers import SentenceTransformer

from app.rag.config import get_model_name, get_storage_settings, load_environment
from app.rag.embeddings import create_embedder, embed_texts
from app.rag.vector_store import get_chroma_client


class RetrievalResult(TypedDict):
    """A plain dictionary describing one passage and its original provenance."""

    text: str
    filename: str
    page_number: int
    document_id: str
    chunk_index: int
    distance: float


def retrieve(query: str, top_k: int = 5, *,
             embedder: SentenceTransformer | None = None) -> list[RetrievalResult]:
    """Return up to top_k passages in Chroma relevance order (lower distance first).

    Empty collections return []; invalid input, missing stores and model-name
    mismatches raise ValueError. Never creates a collection or indexes documents.
    Optional embedder must use the configured indexing model; callers can reuse it
    across related searches. Omitting it preserves the existing loading behavior.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must contain non-whitespace text.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    load_environment()
    directory, collection_name = get_storage_settings()
    if not directory.is_dir():
        raise ValueError("Chroma storage directory is missing. Index a PDF first.")
    client = get_chroma_client(str(directory))
    try:
        collection = client.get_collection(name=collection_name, embedding_function=None)
    except NotFoundError as exc:
        raise ValueError(f"Collection '{collection_name}' does not exist. Index a PDF first.") from exc

    model_name = get_model_name()
    stored_model = (collection.metadata or {}).get("embedding_model")
    if stored_model != model_name:
        raise ValueError(
            "Embedding model does not match the indexed collection (or its model metadata "
            "is missing). Restore the indexing EMBEDDING_MODEL configuration."
        )
    count = collection.count()
    if count == 0:
        return []
    # Exactly the same CPU loader and normalized encoding used during indexing.
    model = create_embedder(model_name) if embedder is None else embedder
    vectors = embed_texts(model, [query.strip()])
    response = collection.query(
        query_embeddings=vectors, n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    documents = response["documents"]
    metadatas = response["metadatas"]
    distances = response["distances"]
    if documents is None or metadatas is None or distances is None:
        raise ValueError("Collection returned incomplete passage data.")
    results: list[RetrievalResult] = []
    for text, metadata, distance in zip(documents[0], metadatas[0], distances[0], strict=True):
        if text is None or metadata is None:
            raise ValueError("Indexed passage is missing text or metadata. Reindex into a new collection.")
        try:
            results.append(RetrievalResult(
                text=text, filename=str(metadata["filename"]),
                page_number=int(metadata["page_number"]),
                document_id=str(metadata["document_id"]),
                chunk_index=int(metadata["chunk_index"]), distance=float(distance),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Indexed passage has invalid provenance metadata. Reindex into a new collection.") from exc
    return results


def main() -> None:
    """Print ranked passages for a positional query and optional --top-k value."""
    parser = argparse.ArgumentParser(description="Search indexed PDF passages locally.")
    parser.add_argument("query", help="Natural-language question enclosed in quotes")
    parser.add_argument("--top-k", type=int, default=5, help="Maximum passages (default: 5)")
    args = parser.parse_args()
    try:
        results = retrieve(args.query, args.top_k)
    except (ValueError, OSError, RuntimeError, ChromaError) as exc:
        parser.exit(1, f"Retrieval failed: {exc}\n")
    if not results:
        print("Collection is empty. Index a PDF before searching.")
    for rank, result in enumerate(results, start=1):
        print(f"\n[{rank}] {result['filename']} | page {result['page_number']} "
              f"| chunk {result['chunk_index']} | distance {result['distance']:.6f}")
        print(f"Document ID: {result['document_id']}")
        print(result["text"])


if __name__ == "__main__":
    main()
