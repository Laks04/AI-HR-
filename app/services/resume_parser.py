"""
Extracts plain text from PDF/DOCX bytes. Local, free, no external API calls.
Deliberately defensive: malformed/corrupt files should raise a clean
ValueError, never crash the process.
"""
import io

import docx
import pdfplumber


class ResumeParseError(ValueError):
    pass


def extract_text(file_bytes: bytes, content_type: str) -> str:
    try:
        if content_type == "application/pdf":
            return _extract_pdf(file_bytes)
        return _extract_docx(file_bytes)
    except ResumeParseError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ResumeParseError(f"Could not parse resume: {e}") from e


def _extract_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    text = "\n".join(text_parts).strip()
    if not text:
        raise ResumeParseError("No extractable text found (resume may be a scanned image).")
    return text


def _extract_docx(file_bytes: bytes) -> str:
    document = docx.Document(io.BytesIO(file_bytes))
    text = "\n".join(p.text for p in document.paragraphs).strip()
    if not text:
        raise ResumeParseError("No extractable text found in DOCX.")
    return text
