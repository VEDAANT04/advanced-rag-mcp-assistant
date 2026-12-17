"""Upload helpers independent of Streamlit and the RAG backend."""

import hashlib
from pathlib import Path
import re


def safe_pdf_name(filename: str) -> str:
    """Return a portable PDF basename; reject paths and other extensions."""
    if not filename or '/' in filename or '\\' in filename:
        raise ValueError('Use a plain PDF filename without directory paths.')
    if Path(filename).suffix.lower() != '.pdf':
        raise ValueError('Only PDF files are accepted.')
    stem = re.sub(r'[^A-Za-z0-9_-]+', '_', Path(filename).stem).strip('_')[:80]
    return f"document_{stem or 'upload'}.pdf"


def save_uploaded_pdf(filename: str, data: bytes, directory: Path,
                      content_type: str | None = None) -> Path:
    """Save PDF bytes under a stable content hash without overwriting files.

    Prefixes avoid Windows device names. Actual PDF parsing stays in the backend.
    """
    name = safe_pdf_name(filename)
    if content_type not in (None, '', 'application/pdf', 'application/octet-stream'):
        raise ValueError('Only PDF uploads are accepted.')
    if not data:
        raise ValueError('The uploaded PDF is empty.')
    if not data.startswith(b'%PDF-'):
        raise ValueError('The uploaded file has no PDF header.')
    root = directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / hashlib.sha256(data).hexdigest()
    target = folder / name
    if folder.is_symlink() or target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError('The upload destination is unsafe.')
    folder.mkdir(exist_ok=True)
    try:
        with target.open('xb') as handle:
            handle.write(data)
    except FileExistsError:
        if target.read_bytes() != data:
            raise ValueError('An existing upload differs; no file was overwritten.') from None
    return target
