"""Offline upload helper tests: no Streamlit, model, database or network calls."""

import hashlib
from pathlib import Path

import pytest

from frontend.ui_helpers import safe_pdf_name, save_uploaded_pdf


@pytest.mark.parametrize('name', ['../report.pdf', '..\\report.pdf', '/report.pdf', 'C:\\report.pdf', '', 'report.txt'])
def test_reject_unsafe_names(name: str) -> None:
    """Reject paths and non-PDF extensions before writing anything."""
    with pytest.raises(ValueError):
        safe_pdf_name(name)


def test_portable_filename() -> None:
    """Sanitize punctuation, cap length and avoid Windows reserved device names."""
    assert safe_pdf_name('CON.PDF') == 'document_CON.pdf'
    assert safe_pdf_name('Quarterly report (1).pdf') == 'document_Quarterly_report_1.pdf'
    assert len(safe_pdf_name('a' * 200 + '.pdf')) < 100


def test_save_and_repeat(tmp_path: Path) -> None:
    """Repeated content gets the same safe path without duplicate files."""
    data = b'%PDF-1.4\ntest bytes'
    root = tmp_path / 'uploads'
    path = save_uploaded_pdf('report.pdf', data, root, 'application/pdf')
    assert path.read_bytes() == data
    assert path.parent.name == hashlib.sha256(data).hexdigest()
    assert path.resolve().is_relative_to(root.resolve())
    assert save_uploaded_pdf('report.pdf', data, root) == path
    assert len(list(root.rglob('*.pdf'))) == 1


def test_different_content_never_overwrites(tmp_path: Path) -> None:
    """Identically named documents with different bytes use separate directories."""
    first = save_uploaded_pdf('report.pdf', b'%PDF-1.4\nfirst', tmp_path)
    second = save_uploaded_pdf('report.pdf', b'%PDF-1.4\nsecond', tmp_path)
    assert first != second
    assert first.read_bytes() == b'%PDF-1.4\nfirst'


def test_existing_conflict_preserved(tmp_path: Path) -> None:
    """An altered file at the expected destination is never replaced."""
    data = b'%PDF-1.4\noriginal'
    path = save_uploaded_pdf('report.pdf', data, tmp_path)
    path.write_bytes(b'unrelated existing file')
    with pytest.raises(ValueError, match='no file was overwritten'):
        save_uploaded_pdf('report.pdf', data, tmp_path)
    assert path.read_bytes() == b'unrelated existing file'


@pytest.mark.parametrize('data, mime', [
    (b'', 'application/pdf'), (b'not a PDF', 'application/pdf'),
    (b'%PDF-1.4', 'text/plain'),
])
def test_invalid_upload(tmp_path: Path, data: bytes, mime: str) -> None:
    """Empty data, missing headers and incorrect MIME types fail before persistence."""
    root = tmp_path / 'uploads'
    with pytest.raises(ValueError):
        save_uploaded_pdf('report.pdf', data, root, mime)
    assert not root.exists()
