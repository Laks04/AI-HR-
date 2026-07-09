"""
Relational layer for accounts + interview history.

Deliberately separate from the LangGraph SqliteSaver checkpoints (which
hold the full agent state/transcript for each thread_id): this table is a
lightweight, fast-to-query INDEX — who owns which thread_id, what company,
when, what verdict — used for listing/deleting without ever having to
deserialize full graph checkpoints just to render a history list.

Ownership is enforced here: every interview row is tied to a user_id, and
every history/detail/delete endpoint in main.py checks that the requesting
user owns the row before touching the underlying thread_id. This is what
prevents one user from reading or deleting another user's interview by
guessing/reusing a thread_id.
"""
import datetime as dt
import uuid

from sqlalchemy import DateTime, ForeignKey, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc))

    interviews: Mapped[list["InterviewRecord"]] = relationship(back_populates="user")


class InterviewRecord(Base):
    __tablename__ = "interviews"

    thread_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), index=True, nullable=False)
    company_name: Mapped[str] = mapped_column(String(200), nullable=False)
    job_description_snippet: Mapped[str] = mapped_column(String(300), default="")
    status: Mapped[str] = mapped_column(String(20), default="in_progress")  # in_progress | complete
    overall_verdict: Mapped[str] = mapped_column(String(50), default="")
    match_score: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc))
    completed_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)

    user: Mapped["User"] = relationship(back_populates="interviews")


_engine = None
_SessionLocal = None


def _get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(settings.DATABASE_URL, connect_args={"check_same_thread": False})
        if settings.DATABASE_URL.startswith("sqlite"):
            # WAL mode lets readers and a writer proceed concurrently instead
            # of blocking on SQLite's default file lock — meaningfully safer
            # under FastAPI's threadpool-backed concurrent request handling.
            with _engine.connect() as conn:
                conn.exec_driver_sql("PRAGMA journal_mode=WAL")
        Base.metadata.create_all(_engine)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def get_session() -> Session:
    """FastAPI dependency — yields a DB session, always closed after the request."""
    _get_engine()
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_owned_interview(db: Session, thread_id: str, user_id: str) -> InterviewRecord | None:
    """
    Central ownership check used by every history/detail/delete endpoint.
    Returns None if the interview doesn't exist OR belongs to someone else
    — callers should turn None into a 404, never a 403, so as not to leak
    which thread_ids exist to users who don't own them.
    """
    record = db.get(InterviewRecord, thread_id)
    if record is None or record.user_id != user_id:
        return None
    return record
