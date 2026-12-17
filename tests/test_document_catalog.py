"""Metadata-only inventory tests with a mocked client; no real Chroma is opened."""

from pathlib import Path
from unittest.mock import Mock, call

from chromadb.errors import NotFoundError
import pytest

from app.rag import document_catalog as catalog


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Replace environment loading and the persistent client before every read."""
    monkeypatch.setattr(catalog, 'load_environment', Mock())
    monkeypatch.setattr(catalog, 'get_storage_settings', lambda: (tmp_path, 'configured_collection'))
    collection = Mock()
    client = Mock()
    client.get_collection.return_value = collection
    factory = Mock(return_value=client)
    monkeypatch.setattr(catalog, 'get_chroma_client', factory)
    return collection, client, factory


def test_metadata_only_batched_inventory(store, monkeypatch: pytest.MonkeyPatch) -> None:
    """Group content IDs across batches and keep same-name different documents separate."""
    collection, client, factory = store
    monkeypatch.setattr(catalog, '_METADATA_BATCH_SIZE', 2)
    collection.count.return_value = 4
    collection.get.side_effect = [
        {'ids': ['1', '2'], 'metadatas': [
            {'document_id': 'a', 'filename': 'z.pdf'}, {'document_id': 'b', 'filename': 'a.pdf'}]},
        {'ids': ['3', '4'], 'metadatas': [
            {'document_id': 'a', 'filename': 'a.pdf'}, {'document_id': 'a', 'filename': 'z.pdf'}]},
    ]
    assert catalog.list_indexed_documents() == [
        dict(document_id='a', filename='a.pdf', chunk_count=3),
        dict(document_id='b', filename='a.pdf', chunk_count=1),
    ]
    catalog.load_environment.assert_called_once_with()
    factory.assert_called_once()
    client.get_collection.assert_called_once_with(name='configured_collection', embedding_function=None)
    assert collection.get.call_args_list == [
        call(limit=2, offset=0, include=['metadatas']), call(limit=2, offset=2, include=['metadatas'])]
    client.get_or_create_collection.assert_not_called()
    collection.query.assert_not_called()
    collection.upsert.assert_not_called()


def test_empty_collection(store) -> None:
    collection, _, _ = store
    collection.count.return_value = 0
    assert catalog.list_indexed_documents() == []
    collection.get.assert_not_called()


def test_missing_storage(store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, factory = store
    monkeypatch.setattr(catalog, 'get_storage_settings', lambda: (tmp_path / 'missing', 'configured_collection'))
    with pytest.raises(ValueError, match='storage directory is missing'):
        catalog.list_indexed_documents()
    factory.assert_not_called()
    assert not (tmp_path / 'missing').exists()


def test_missing_collection(store) -> None:
    _, client, _ = store
    client.get_collection.side_effect = NotFoundError('raw backend detail')
    with pytest.raises(ValueError, match='Configured Chroma collection does not exist') as caught:
        catalog.list_indexed_documents()
    assert 'raw backend detail' not in str(caught.value)
    client.get_or_create_collection.assert_not_called()


@pytest.mark.parametrize('metadata', [None, {}, {'filename': 'a.pdf'},
                                      {'document_id': 'id', 'filename': ''},
                                      {'document_id': 3, 'filename': 'a.pdf'}])
def test_bad_provenance(store, metadata) -> None:
    collection, _, _ = store
    collection.count.return_value = 1
    collection.get.return_value = {'ids': ['1'], 'metadatas': [metadata]}
    with pytest.raises(ValueError, match='provenance'):
        catalog.list_indexed_documents()


@pytest.mark.parametrize('records', [
    {'ids': [], 'metadatas': []}, {'ids': ['1'], 'metadatas': None},
    {'ids': ['1', '2'], 'metadatas': [{'document_id': 'id', 'filename': 'a.pdf'}]},
])
def test_incomplete_batch(store, records) -> None:
    collection, _, _ = store
    collection.count.return_value = 2
    collection.get.return_value = records
    with pytest.raises(ValueError, match='incomplete metadata'):
        catalog.list_indexed_documents()


def test_backend_failure_propagates_to_tool_boundary(store) -> None:
    collection, _, _ = store
    collection.count.side_effect = OSError('database unavailable')
    with pytest.raises(OSError):
        catalog.list_indexed_documents()
