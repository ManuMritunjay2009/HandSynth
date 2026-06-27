"""Extracts plain text from PDF, DOCX, or plain-text input files."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class DocumentParseError(Exception):
    pass


def parse_document(document_path: str | Path) -> str:
    """Return the plain-text content of a PDF, DOCX, or TXT file.

    Paragraphs are separated by double newlines.
    """
    path = Path(document_path)
    if not path.exists():
        raise DocumentParseError(f"File not found: {document_path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _parse_txt(path)
    elif suffix == ".pdf":
        return _parse_pdf(path)
    elif suffix in (".docx", ".doc"):
        return _parse_docx(path)
    else:
        raise DocumentParseError(
            f"Unsupported file type '{suffix}'. Please use .txt, .pdf, or .docx."
        )


def _parse_txt(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return text.strip()


def _parse_pdf(path: Path) -> str:
    try:
        import PyPDF2

        reader = PyPDF2.PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n\n".join(pages).strip()
        if not text:
            raise DocumentParseError(
                "Could not extract text from this PDF. "
                "If it is a scanned document, please copy and paste the text into a .txt file."
            )
        return text
    except ImportError:
        raise DocumentParseError("PyPDF2 not installed. Run: pip install PyPDF2")
    except DocumentParseError:
        raise
    except Exception as e:
        raise DocumentParseError(
            f"Failed to read PDF: {e}. "
            "Try copying the text into a .txt file and uploading that instead."
        )


def _parse_docx(path: Path) -> str:
    try:
        import docx

        doc = docx.Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except ImportError:
        raise DocumentParseError("python-docx not installed. Run: pip install python-docx")
    except Exception as e:
        raise DocumentParseError(f"Failed to read DOCX: {e}")
