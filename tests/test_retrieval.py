"""Real temporary Chroma searches with deterministic, offline embedding doubles."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app.rag import retrieval
from app.rag.config import DEFAULT_MODEL
from app.rag.vector_store import get_chroma_client, store_chunks


@pytest.fixture
def search_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Mock, Mock]:
    """Isolate storage/config and replace only model loading/encoding."""
    directory = tmp_path / "chroma"
    monkeypatch.setattr(retrieval, "load_environment", lambda: None)
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(directory))
    monkeypatch.setenv("CHROMA_COLLECTION", "test_passages")
    monkeypatch.setenv("EMBEDDING_MODEL", DEFAULT_MODEL)
    loader = Mock(return_value=object())
    encoder = Mock(return_value=[[1.0, 0.0, 0.0]])
    monkeypatch.setattr(retrieval, "create_embedder", loader)
    monkeypatch.setattr(retrieval, "embed_texts", encoder)
    return directory, loader, encoder


def seed_passages(directory: Path) -> None:
    """Persist known unit vectors through the production indexing function."""
    chunks = [Document(page_content=text, metadata={
        "filename": "sample.pdf", "page_number": index + 1,
        "document_id": "sample-document", "chunk_index": index,
        "start_index": 0,
    }) for index, text in enumerate(["Nearest passage", "Middle passage", "Farthest passage"])]
    store_chunks(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
                 str(directory), "test_passages", DEFAULT_MODEL)


def test_ranking_metadata_and_shared_encoding(search_store: tuple[Path, Mock, Mock]) -> None:
    """Return Chroma's distance order and original source fields without new writes."""
    directory, loader, encoder = search_store
    seed_passages(directory)
    results = retrieval.retrieve("  Explain the topic  ", top_k=2)
    assert [result["text"] for result in results] == ["Nearest passage", "Middle passage"]
    assert [result["distance"] for result in results] == pytest.approx([0.0, 2.0])
    assert results[0] == {
        "text": "Nearest passage", "filename": "sample.pdf", "page_number": 1,
        "document_id": "sample-document", "chunk_index": 0, "distance": pytest.approx(0.0),
    }
    loader.assert_called_once_with(DEFAULT_MODEL)
    encoder.assert_called_once_with(loader.return_value, ["Explain the topic"])
    assert get_chroma_client(str(directory)).get_collection("test_passages").count() == 3


def test_default_and_oversized_top_k(search_store: tuple[Path, Mock, Mock]) -> None:
    """Default five and larger limits return all three available passages."""
    directory, _, _ = search_store
    seed_passages(directory)
    assert len(retrieval.retrieve("topic")) == 3
    assert len(retrieval.retrieve("topic", 100)) == 3
    assert len(retrieval.retrieve("topic", 1)) == 1


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query(query: str, search_store: tuple[Path, Mock, Mock]) -> None:
    """Reject empty queries before any model load or database creation."""
    directory, loader, _ = search_store
    with pytest.raises(ValueError, match="Query"):
        retrieval.retrieve(query)
    loader.assert_not_called()
    assert not directory.exists()


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(top_k: int, search_store: tuple[Path, Mock, Mock]) -> None:
    """Reject nonpositive and noninteger limits early."""
    with pytest.raises(ValueError, match="positive integer"):
        retrieval.retrieve("topic", top_k)


def test_missing_directory(search_store: tuple[Path, Mock, Mock]) -> None:
    """Do not create storage when no indexed database exists."""
    directory, loader, _ = search_store
    with pytest.raises(ValueError, match="directory is missing"):
        retrieval.retrieve("topic")
    assert not directory.exists()
    loader.assert_not_called()


def test_missing_collection(search_store: tuple[Path, Mock, Mock]) -> None:
    """Report missing collections rather than creating them."""
    directory, loader, _ = search_store
    client = get_chroma_client(str(directory))
    with pytest.raises(ValueError, match="does not exist"):
        retrieval.retrieve("topic")
    assert client.count_collections() == 0
    loader.assert_not_called()


def test_empty_collection(search_store: tuple[Path, Mock, Mock]) -> None:
    """Return an empty list without loading a model for an empty collection."""
    directory, loader, encoder = search_store
    get_chroma_client(str(directory)).create_collection(
        "test_passages", embedding_function=None, metadata={"embedding_model": DEFAULT_MODEL},
    )
    assert retrieval.retrieve("topic") == []
    loader.assert_not_called()
    encoder.assert_not_called()


@pytest.mark.parametrize("metadata", [{"embedding_model": "different-model"}, {"other": "value"}])
def test_model_guard(metadata: dict[str, str], search_store: tuple[Path, Mock, Mock]) -> None:
    """Reject mismatched or unknown models before query embedding."""
    directory, loader, _ = search_store
    get_chroma_client(str(directory)).create_collection(
        "test_passages", embedding_function=None, metadata=metadata,
    )
    with pytest.raises(ValueError, match="Embedding model"):
        retrieval.retrieve("topic")
    loader.assert_not_called()


def test_cli_output(search_store: tuple[Path, Mock, Mock], monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str]) -> None:
    """CLI prints ranked source passages and honors --top-k."""
    directory, _, _ = search_store
    seed_passages(directory)
    monkeypatch.setattr("sys.argv", ["retrieval", "topic", "--top-k", "1"])
    retrieval.main()
    output = capsys.readouterr().out
    assert "[1] sample.pdf | page 1 | chunk 0 | distance" in output
    assert "Nearest passage" in output
    assert "Middle passage" not in output


def test_reuse_injected_embedder(search_store: tuple[Path, Mock, Mock]) -> None:
    """Injected models skip loading while preserving the normal ranking and encoder."""
    directory, loader, encoder = search_store
    seed_passages(directory)
    normal = retrieval.retrieve('first query', top_k=2)
    loader.assert_called_once_with(DEFAULT_MODEL)
    loader.reset_mock()
    shared_model = object()
    first = retrieval.retrieve('first query', top_k=2, embedder=shared_model)
    second = retrieval.retrieve('second query', top_k=2, embedder=shared_model)
    loader.assert_not_called()
    assert first == normal == second
    assert encoder.call_args_list[-2].args == (shared_model, ['first query'])
    assert encoder.call_args_list[-1].args == (shared_model, ['second query'])
