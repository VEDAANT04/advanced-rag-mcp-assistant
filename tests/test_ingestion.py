"""Generate small PDF fixtures locally; no network or embedding model needed."""

from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

from app.rag.ingestion import load_pdf


def write_pdf(path: Path, texts: list[str]) -> None:
    """Write simple ASCII text pages using PDF's built-in Helvetica font."""
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = stream
    with path.open("wb") as output:
        writer.write(output)


def test_extracts_pages_and_metadata(tmp_path: Path) -> None:
    """Real PDF extraction keeps text, filenames and original page numbers."""
    path = tmp_path / "sample.pdf"
    write_pdf(path, ["First page", "", "Third page"])
    pages = load_pdf(path)
    assert [page.page_content for page in pages] == ["First page", "Third page"]
    assert [page.metadata["page_number"] for page in pages] == [1, 3]
    assert all(page.metadata["filename"] == "sample.pdf" for page in pages)
    document_id = pages[0].metadata["document_id"]
    assert len(document_id) == 64
    assert all(page.metadata["document_id"] == document_id for page in pages)
    assert load_pdf(path)[0].metadata["document_id"] == document_id
    copy = tmp_path / "copy.pdf"
    copy.write_bytes(path.read_bytes())
    assert load_pdf(copy)[0].metadata["document_id"] == document_id
    write_pdf(path, ["Different document"])
    assert load_pdf(path)[0].metadata["document_id"] != document_id


def test_missing_and_wrong_extension(tmp_path: Path) -> None:
    """Invalid paths fail before PDF parsing."""
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "missing.pdf")
    with pytest.raises(ValueError, match=".pdf"):
        load_pdf(tmp_path / "notes.txt")


def test_blank_and_corrupt_pdf(tmp_path: Path) -> None:
    """Unsupported empty input and malformed PDFs produce useful errors."""
    path = tmp_path / "blank.pdf"
    write_pdf(path, [""])
    with pytest.raises(ValueError, match="no extractable text"):
        load_pdf(path)
    path.write_bytes(b"not a PDF")
    with pytest.raises(ValueError, match="Could not read PDF"):
        load_pdf(path)


def test_encrypted_pdf(tmp_path: Path) -> None:
    """Encrypted PDFs fail explicitly without requesting credentials."""
    path = tmp_path / "locked.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("test-password")
    with path.open("wb") as output:
        writer.write(output)
    with pytest.raises(ValueError, match="Encrypted"):
        load_pdf(path)
