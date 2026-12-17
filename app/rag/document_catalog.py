"""List document identities from existing Chroma metadata without model loading."""

from typing import TypedDict

from chromadb.errors import NotFoundError

from app.rag.config import get_storage_settings, load_environment
from app.rag.vector_store import get_chroma_client


_METADATA_BATCH_SIZE = 256


class IndexedDocument(TypedDict):
    """One content identity and its stored chunk count, not PDF page count."""

    document_id: str
    filename: str
    chunk_count: int


def list_indexed_documents() -> list[IndexedDocument]:
    """Group metadata by document ID, never creating collections or indexing data.

    Multiple stored filenames for an identity use the lexicographically first
    name as a representative. Counts describe stored records, including partial
    indexing; they do not assert that a document is completely indexed.
    """
    load_environment()
    directory, collection_name = get_storage_settings()
    if not directory.is_dir():
        raise ValueError("Chroma storage directory is missing. Index a PDF first.")
    client = get_chroma_client(str(directory))
    try:
        collection = client.get_collection(name=collection_name, embedding_function=None)
    except NotFoundError:
        raise ValueError("Configured Chroma collection does not exist. Index a PDF first.") from None

    count = collection.count()
    documents: dict[str, IndexedDocument] = {}
    offset = 0
    while offset < count:
        records = collection.get(limit=_METADATA_BATCH_SIZE, offset=offset, include=["metadatas"])
        ids = records["ids"]
        metadata = records["metadatas"]
        if not ids or metadata is None or len(metadata) != len(ids):
            raise ValueError("Collection returned incomplete metadata or changed during listing; retry.")
        for item in metadata:
            if not isinstance(item, dict):
                raise ValueError("Indexed document has missing provenance metadata.")
            document_id, filename = item.get("document_id"), item.get("filename")
            if (not isinstance(document_id, str) or not document_id.strip()
                    or not isinstance(filename, str) or not filename.strip()):
                raise ValueError("Indexed document has invalid provenance metadata.")
            if document_id not in documents:
                documents[document_id] = IndexedDocument(
                    document_id=document_id, filename=filename, chunk_count=0,
                )
            document = documents[document_id]
            document["filename"] = min(document["filename"], filename)
            document["chunk_count"] += 1
        offset += len(ids)
    return [documents[key] for key in sorted(documents)]
