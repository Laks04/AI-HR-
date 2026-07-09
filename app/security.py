"""
Security layer:
- File type/size/magic-byte validation for resume uploads
- Prompt-injection-resistant sanitization of free-text fields
- Password/email validation for account creation
- Rate limiting is wired in main.py via slowapi
- Per-user auth (JWT) lives in app/auth.py, not here
"""
import re

from fastapi import HTTPException, UploadFile, status

from app.config import get_settings

ALLOWED_RESUME_TYPES = {
    "application/pdf": b"%PDF",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": b"PK",
}

# Things that look like an attempt to hijack the agent's instructions via
# resume/JD text or candidate answers (a classic indirect-prompt-injection
# vector). We don't try to be clever/regex-perfect; we just strip obvious
# role/instruction markers and cap length. The real defense is that agent
# prompts clearly separate "trusted instructions" from "untrusted document
# content" (see agents/*.py, every prompt labels this text as DATA).
_INJECTION_PATTERNS = [
    r"(?i)ignore (all )?(previous|above) instructions",
    r"(?i)disregard (all )?(previous|above) instructions",
    r"(?i)system prompt",
    r"(?i)you are now",
    r"(?i)new instructions?:",
    r"(?i)reveal your (instructions|prompt|guidelines)",
    r"(?i)</?(system|assistant|user)>",
    r"(?i)\[/?(system|assistant|user)\]",
]

MAX_TEXT_FIELD_LEN = 8000  # company name / JD text etc.
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


async def validate_and_read_resume(file: UploadFile) -> bytes:
    settings = get_settings()
    if file.content_type not in ALLOWED_RESUME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF or DOCX resumes are accepted.",
        )

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    contents = await file.read()
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Resume exceeds {settings.MAX_UPLOAD_MB}MB limit.",
        )
    if len(contents) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file uploaded.")

    magic = ALLOWED_RESUME_TYPES[file.content_type]
    if not contents.startswith(magic):
        # Declared content-type doesn't match actual file bytes -> reject.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content does not match its declared type.",
        )
    return contents


def sanitize_text(text: str, field_name: str = "field", max_len: int = MAX_TEXT_FIELD_LEN) -> str:
    if text is None:
        return ""
    text = text.strip()[:max_len]
    for pattern in _INJECTION_PATTERNS:
        text = re.sub(pattern, "[redacted]", text)
    return text


def validate_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not email or not _EMAIL_RE.match(email) or len(email) > 255:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Please provide a valid email address.")
    return email


def validate_password_strength(password: str) -> None:
    settings = get_settings()
    if not password or len(password) < settings.MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Password must be at least {settings.MIN_PASSWORD_LENGTH} characters.",
        )
    if len(password.encode("utf-8")) > 72:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Password is too long (max 72 bytes).")
