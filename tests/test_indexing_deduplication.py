"""Persistent deduplication tests using temporary Chroma and offline embeddings."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app.rag import pipeline, embeddings, vector_store


def test_persistent_document_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Same bytes skip across names/calls; different bytes still index normally."""
    monkeypatch.setattr(pipeline, 'load_environment', lambda: None)
    monkeypatch.setattr(pipeline, 'get_storage_settings', lambda: (tmp_path / 'db', 'dedup_test'))
    monkeypatch.setattr(pipeline, 'get_model_name', lambda: 'offline-model')
    monkeypatch.setenv('CHUNK_SIZE', '800')
    monkeypatch.setenv('CHUNK_OVERLAP', '100')

    def pages(path: str | Path) -> list[Document]:
        file = Path(path)
        return [Document(page_content='Searchable text ' + file.read_text(), metadata={
            'filename': file.name, 'document_id': sha256(file.read_bytes()).hexdigest(), 'page_number': 1,
        })]

    monkeypatch.setattr(pipeline, 'load_pdf', pages)
    loader = Mock(return_value=object())
    encoder = Mock(side_effect=lambda model, texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(embeddings, 'create_embedder', loader)
    monkeypatch.setattr(embeddings, 'embed_texts', encoder)
    first = tmp_path / 'sample.pdf'
    renamed = tmp_path / 'document_sample.pdf'
    other = tmp_path / 'other.pdf'
    first.write_text('same bytes')
    renamed.write_bytes(first.read_bytes())
    other.write_text('different bytes')
    result = pipeline.index_pdf(first)
    assert result['status'] == 'indexed'
    assert result['pages'] == 1
    assert result['chunks'] == 1
    for file in (first, renamed):
        repeated = pipeline.index_pdf(file)
        assert repeated['status'] == 'already_indexed'
        assert repeated['document_id'] == result['document_id']
        assert repeated['chunks'] == result['chunks']
    loader.assert_called_once()
    encoder.assert_called_once()
    assert pipeline.index_pdf(other)['status'] == 'indexed'
    collection = vector_store.get_chroma_client(str(tmp_path / 'db')).get_collection('dedup_test')
    assert collection.count() == 2


def test_partial_write_not_complete(tmp_path: Path) -> None:
    """A failed batch sequence is not treated as a completely indexed document."""
    client = vector_store.get_chroma_client(str(tmp_path / 'db'))
    collection = client.get_or_create_collection('partial_test', embedding_function=None,
                                                metadata={'embedding_model': 'offline-model'})
    collection.upsert(ids=['one'], embeddings=[[1.0, 0.0]],
                      metadatas=[{'document_id': 'doc', 'expected_chunks': 2}])
    assert vector_store.indexed_document_chunks('doc', str(tmp_path / 'db'),
                                                'partial_test', 'offline-model') == 0


def test_chunk_ids_ignore_filename(tmp_path: Path) -> None:
    """Even direct upserts use logical content/location rather than filenames."""
    metadata = dict(document_id='doc', chunk_index=0, page_number=1, start_index=0)
    for filename in ('sample.pdf', 'renamed.pdf'):
        chunk = Document(page_content='Same passage', metadata={**metadata, 'filename': filename})
        vector_store.store_chunks([chunk], [[1.0, 0.0]], str(tmp_path), 'identity_test', 'offline-model')
    assert vector_store.get_chroma_client(str(tmp_path)).get_collection('identity_test').count() == 1
