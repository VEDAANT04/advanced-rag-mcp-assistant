"""Extract searchable PDF text without sending documents to an API."""

from hashlib import sha256
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def load_pdf(path: str | Path) -> list[Document]:
    """Return nonempty pages with filename, one-based page and content hash ID.

    Blank pages are skipped; original page numbers are retained. Image-only
    PDFs require OCR, which this phase does not implement.
    """
    pdf_path = Path(path)
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Expected a .pdf file.")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF does not exist: {pdf_path}")

    try:
        with pdf_path.open("rb") as stream:
            document_id = sha256(stream.read()).hexdigest()
            stream.seek(0)
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported. Use an unlocked copy.")
            pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append(Document(page_content=text, metadata={
                        "filename": pdf_path.name,
                        "page_number": page_number,
                        "document_id": document_id,
                    }))
    except (PdfReadError, OSError) as exc:
        raise ValueError(f"Could not read PDF {pdf_path.name}: {exc}") from exc

    if not pages:
        raise ValueError("PDF contains no extractable text. Scanned PDFs need OCR.")
    return pages
