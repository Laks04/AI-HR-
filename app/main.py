"""
FastAPI application: AI HR — a supervisor-routed multi-agent interview
system with real per-user accounts.

Two storage layers, deliberately separate:
  - LangGraph SqliteSaver checkpoints: full agent state per thread_id
    (transcript, resume analysis, company research, feedback) — the
    source of truth for interview content.
  - SQLAlchemy `interviews` table (app/db.py): a lightweight per-user
    index (who owns which thread_id, company, verdict, timestamps) used
    for fast history listing/deletion without deserializing full graph
    state just to render a list.

Every interview-scoped endpoint below checks ownership via
`get_owned_interview()` before touching a thread_id — this is the fix for
the old design's structural flaw, where a single shared API key granted
access to every user's interviews with no isolation at all.
"""
import datetime as dt
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.agents.graph import get_graph
from app.agents.llm import LLMUnavailableError
from app.auth import create_access_token, get_current_user, hash_password, verify_password
from app.config import get_settings
from app.db import InterviewRecord, User, get_owned_interview, get_session
from app.logging_config import configure_logging, get_logger, safe_hash
from app.models.schemas import (
    AnswerRequest,
    AnswerResponse,
    FeedbackResponse,
    HealthResponse,
    InterviewDetailResponse,
    InterviewListItem,
    LoginRequest,
    RegisterRequest,
    ResumeAnalysisResponse,
    StartInterviewResponse,
    TokenResponse,
)
from app.security import sanitize_text, validate_and_read_resume, validate_email, validate_password_strength
from app.services import vector_store
from app.services.resume_parser import ResumeParseError, extract_text

configure_logging()
logger = get_logger(__name__)
settings = get_settings()

limiter = Limiter(key_func=get_remote_address, default_limits=[f"{settings.RATE_LIMIT_PER_MINUTE}/minute"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not settings.provider_key_present(settings.LLM_PROVIDER):
        logger.warning(
            "startup_warning",
            msg=f"No API key set for primary provider '{settings.LLM_PROVIDER}'. "
            f"Set {settings.LLM_PROVIDER.upper()}_API_KEY in .env (see .env.example).",
        )
    if settings.using_default_jwt_secret:
        logger.warning(
            "startup_warning",
            msg="JWT_SECRET_KEY is still the default placeholder. Generate a real secret "
            "before any real deployment - every session token is forgeable otherwise.",
        )
    get_graph()  # warm the checkpointer connection at startup, not on first request
    yield
    vector_store.close()


app = FastAPI(title="AI HR - Multi-Agent Interview System", version="3.0.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.exception_handler(LLMUnavailableError)
async def llm_unavailable_handler(request: Request, exc: LLMUnavailableError):
    logger.error("llm_unavailable", error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "The interview service is temporarily unavailable. Please try again shortly."},
    )


def _extract_response(result: dict, thread_id: str) -> AnswerResponse:
    if "__interrupt__" in result and result["__interrupt__"]:
        question = result["__interrupt__"][0].value.get("question")
        return AnswerResponse(thread_id=thread_id, question=question, interview_complete=False, warnings=result.get("warnings", []))
    return AnswerResponse(
        thread_id=thread_id,
        question=None,
        interview_complete=bool(result.get("interview_complete")),
        warnings=result.get("warnings", []),
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        llm_provider=settings.LLM_PROVIDER,
        llm_key_present=settings.provider_key_present(settings.LLM_PROVIDER),
        weaviate_reachable=vector_store.is_reachable(),
    )


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
@app.post("/auth/register", response_model=TokenResponse)
@limiter.limit("10/minute")
async def register(request: Request, body: RegisterRequest, db: Session = Depends(get_session)):
    email = validate_email(body.email)
    validate_password_strength(body.password)
    display_name = sanitize_text(body.display_name, "display_name", max_len=100) or email.split("@")[0]

    if db.query(User).filter(User.email == email).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

    user = User(email=email, password_hash=hash_password(body.password), display_name=display_name)
    db.add(user)
    db.commit()
    db.refresh(user)

    logger.info("user_registered", user_id=user.id)
    token = create_access_token(user.id)
    return TokenResponse(access_token=token, display_name=user.display_name, email=user.email)


@app.post("/auth/login", response_model=TokenResponse)
@limiter.limit("10/minute")
async def login(request: Request, body: LoginRequest, db: Session = Depends(get_session)):
    email = validate_email(body.email)
    user = db.query(User).filter(User.email == email).first()
    # Intentionally identical error for "no such user" and "wrong password" —
    # distinguishing them lets an attacker enumerate registered emails.
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect email or password.")

    logger.info("user_login", user_id=user.id)
    token = create_access_token(user.id)
    return TokenResponse(access_token=token, display_name=user.display_name, email=user.email)


# ---------------------------------------------------------------------------
# Interview session
# ---------------------------------------------------------------------------
@app.post("/interview/start", response_model=StartInterviewResponse)
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def start_interview(
    request: Request,
    company_name: str = Form(...),
    job_description: str = Form(...),
    resume: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
):
    if not settings.provider_key_present(settings.LLM_PROVIDER):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"No API key configured for LLM provider '{settings.LLM_PROVIDER}'. "
                f"Set {settings.LLM_PROVIDER.upper()}_API_KEY in your .env file and restart."
            ),
        )

    company_name = sanitize_text(company_name, "company_name", max_len=200)
    job_description = sanitize_text(job_description, "job_description", max_len=8000)
    if not company_name:
        raise HTTPException(status_code=400, detail="company_name is required.")
    if not job_description:
        raise HTTPException(status_code=400, detail="job_description is required.")

    file_bytes = await validate_and_read_resume(resume)
    try:
        resume_text = extract_text(file_bytes, resume.content_type)
    except ResumeParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    thread_id = str(uuid.uuid4())
    logger.info(
        "interview_start_requested",
        thread_id=thread_id,
        user_id=user.id,
        company=company_name,
        resume_hash=safe_hash(resume_text),
        resume_chars=len(resume_text),
    )

    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {
            "company_name": company_name,
            "job_description": job_description,
            "resume_text": sanitize_text(resume_text, "resume_text", max_len=15000),
            "warnings": [],
        },
        config=config,
    )

    match_score = result.get("resume_jd_match", {}).get("match_score", 0)
    record = InterviewRecord(
        thread_id=thread_id,
        user_id=user.id,
        company_name=company_name,
        job_description_snippet=job_description[:300],
        status="in_progress",
        match_score=match_score,
    )
    db.add(record)
    db.commit()

    resp = _extract_response(result, thread_id)
    return StartInterviewResponse(
        thread_id=thread_id, question=resp.question, interview_complete=resp.interview_complete, warnings=resp.warnings
    )


@app.post("/interview/answer", response_model=AnswerResponse)
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def submit_answer(
    request: Request,
    body: AnswerRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
):
    record = get_owned_interview(db, body.thread_id, user.id)
    if record is None:
        raise HTTPException(status_code=404, detail="Interview not found.")

    graph = get_graph()
    config = {"configurable": {"thread_id": body.thread_id}}
    state = graph.get_state(config)
    if not state.values:
        raise HTTPException(status_code=404, detail="Interview not found.")

    answer = sanitize_text(body.answer, "answer", max_len=6000)
    result = graph.invoke(Command(resume=answer), config=config)

    if result.get("interview_complete"):
        feedback = result.get("final_feedback", {}) or {}
        record.status = "complete"
        record.overall_verdict = feedback.get("overall_verdict", "")
        record.completed_at = dt.datetime.now(dt.timezone.utc)
        db.commit()

    return _extract_response(result, body.thread_id)


@app.get("/interview/feedback", response_model=FeedbackResponse)
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def get_feedback(
    request: Request, thread_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_session)
):
    if get_owned_interview(db, thread_id, user.id) is None:
        raise HTTPException(status_code=404, detail="Interview not found.")
    graph = get_graph()
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not state.values:
        raise HTTPException(status_code=404, detail="Interview not found.")
    if not state.values.get("interview_complete"):
        raise HTTPException(status_code=400, detail="Interview is not yet complete.")
    return FeedbackResponse(feedback=state.values.get("final_feedback", {}))


@app.get("/interview/resume-analysis", response_model=ResumeAnalysisResponse)
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def get_resume_analysis(
    request: Request, thread_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_session)
):
    """
    Surfaces the Resume Analyzer agent's output — match score, matched/
    missing skills, and concrete improvement suggestions — which is
    computed on every interview but previously had no endpoint exposing it.
    Available as soon as /interview/start returns (resume analysis runs
    before the first question is even asked).
    """
    if get_owned_interview(db, thread_id, user.id) is None:
        raise HTTPException(status_code=404, detail="Interview not found.")
    graph = get_graph()
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not state.values:
        raise HTTPException(status_code=404, detail="Interview not found.")
    return ResumeAnalysisResponse(
        resume_profile=state.values.get("resume_profile", {}),
        resume_jd_match=state.values.get("resume_jd_match", {}),
    )


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@app.get("/interviews", response_model=list[InterviewListItem])
@limiter.limit("60/minute")
async def list_interviews(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_session)):
    records = (
        db.query(InterviewRecord)
        .filter(InterviewRecord.user_id == user.id)
        .order_by(InterviewRecord.created_at.desc())
        .all()
    )
    return records


@app.get("/interviews/{thread_id}", response_model=InterviewDetailResponse)
@limiter.limit("60/minute")
async def get_interview_detail(
    request: Request, thread_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_session)
):
    record = get_owned_interview(db, thread_id, user.id)
    if record is None:
        raise HTTPException(status_code=404, detail="Interview not found.")
    graph = get_graph()
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not state.values:
        raise HTTPException(status_code=404, detail="Interview not found.")
    values = state.values
    return InterviewDetailResponse(
        thread_id=thread_id,
        company_name=record.company_name,
        status=record.status,
        transcript=values.get("transcript", []),
        resume_profile=values.get("resume_profile", {}),
        resume_jd_match=values.get("resume_jd_match", {}),
        company_brief=values.get("company_brief", {}),
        final_feedback=values.get("final_feedback"),
        warnings=values.get("warnings", []),
    )


@app.delete("/interviews/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
@limiter.limit("30/minute")
async def delete_interview(
    request: Request, thread_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_session)
):
    record = get_owned_interview(db, thread_id, user.id)
    if record is None:
        raise HTTPException(status_code=404, detail="Interview not found.")

    graph = get_graph()
    try:
        graph.checkpointer.delete_thread(thread_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("checkpoint_delete_failed", thread_id=thread_id, error=str(e))

    db.delete(record)
    db.commit()
    logger.info("interview_deleted", thread_id=thread_id, user_id=user.id)
