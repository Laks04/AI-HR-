import datetime as dt
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=1, max_length=200)
    display_name: str = Field(default="", max_length=100)


class LoginRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=1, max_length=200)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    display_name: str
    email: str


# ---------------------------------------------------------------------------
# Interview session
# ---------------------------------------------------------------------------
class StartInterviewResponse(BaseModel):
    thread_id: str = Field(..., description="Session identifier for this interview.")
    question: Optional[str]
    interview_complete: bool = False
    warnings: list[str] = []


class AnswerRequest(BaseModel):
    thread_id: str
    answer: str = Field(..., min_length=1, max_length=6000)


class AnswerResponse(BaseModel):
    thread_id: str
    question: Optional[str]
    interview_complete: bool
    warnings: list[str] = []


class FeedbackResponse(BaseModel):
    feedback: dict


class ResumeAnalysisResponse(BaseModel):
    resume_profile: dict
    resume_jd_match: dict


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
class InterviewListItem(BaseModel):
    thread_id: str
    company_name: str
    job_description_snippet: str
    status: str
    overall_verdict: str
    match_score: int
    created_at: dt.datetime
    completed_at: Optional[dt.datetime]

    model_config = ConfigDict(from_attributes=True)


class InterviewDetailResponse(BaseModel):
    thread_id: str
    company_name: str
    status: str
    transcript: list[dict]
    resume_profile: dict
    resume_jd_match: dict
    company_brief: dict
    final_feedback: Optional[dict]
    warnings: list[str] = []


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    llm_key_present: bool
    weaviate_reachable: bool
