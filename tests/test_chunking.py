"""Exercise chunk boundaries and provenance without model downloads."""

import pytest
from langchain_core.documents import Document

from app.rag.chunking import chunk_pages


def test_defaults_preserve_metadata_and_input() -> None:
    """Default chunks are bounded and keep their source page metadata."""
    page = Document(page_content="a" * 1900, metadata={
        "filename": "example.pdf", "page_number": 2, "document_id": "doc-1",
    })
    chunks = chunk_pages([page])
    assert len(chunks) > 1
    assert all(0 < len(chunk.page_content) <= 800 for chunk in chunks)
    for index, chunk in enumerate(chunks):
        assert chunk.metadata["filename"] == "example.pdf"
        assert chunk.metadata["page_number"] == 2
        assert chunk.metadata["document_id"] == "doc-1"
        assert chunk.metadata["chunk_index"] == index
        start = chunk.metadata["start_index"]
        assert page.page_content[start:start + len(chunk.page_content)] == chunk.page_content
    assert "chunk_index" not in page.metadata


def test_custom_size_and_overlap() -> None:
    """Character-only input permits exact overlap and full reconstruction."""
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    chunks = chunk_pages([Document(page_content=text)], 10, 3)
    assert [chunk.metadata["start_index"] for chunk in chunks] == [0, 7, 14, 21, 28]
    rebuilt = chunks[0].page_content
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.page_content[-3:] == current.page_content[:3]
        rebuilt += current.page_content[3:]
    assert rebuilt == text


def test_pages_do_not_merge() -> None:
    """Chunking never mixes text or provenance from adjacent pages."""
    pages = [Document(page_content=text, metadata={"page_number": number})
             for number, text in enumerate(["First page", "Second page"], start=1)]
    chunks = chunk_pages(pages)
    assert [chunk.metadata["page_number"] for chunk in chunks] == [1, 2]
    assert [chunk.page_content for chunk in chunks] == ["First page", "Second page"]
    assert chunk_pages([]) == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)])
def test_invalid_configuration(size: int, overlap: int) -> None:
    """Reject configurations that cannot produce meaningful chunks."""
    with pytest.raises(ValueError):
        chunk_pages([], size, overlap)
