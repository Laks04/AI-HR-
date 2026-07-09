"""
Shared state for the supervisor-routed LangGraph. Unlike a fixed pipeline,
`stage` + `route` are written by the Supervisor at runtime and read by
LangGraph's conditional-edge router — control flow is a data-dependent
decision, not a hardcoded edge list. Includes real loops: the supervisor
can send execution back to resume_analyzer/company_researcher for a retry,
and cycles through ask_question -> record_answer -> supervisor repeatedly
for as many questions/follow-ups as the interview actually needs.
"""
from typing import Literal, Optional, TypedDict


class InterviewTurn(TypedDict):
    role: Literal["interviewer", "candidate"]
    content: str


Stage = Literal[
    "start",
    "resume_analyzed",
    "researched",
    "planned",
    "answered",
    "done",
]


class InterviewState(TypedDict, total=False):
    # ---- inputs (set once, at session start) ----
    company_name: str
    job_description: str
    resume_text: str

    # ---- supervisor control fields ----
    stage: Stage
    route: str  # name of next node, or "__end__" — read by the conditional edge

    resume_analysis_attempts: int
    research_attempts: int
    followups_on_current: int

    # ---- resume analyzer output ----
    resume_profile: dict
    resume_jd_match: dict

    # ---- company researcher output ----
    company_brief: dict

    # ---- interviewer state ----
    question_plan: list[dict]
    current_question_index: int
    transcript: list[InterviewTurn]
    last_question: Optional[str]
    pending_answer: Optional[str]
    interview_complete: bool
    final_feedback: Optional[dict]

    # ---- diagnostics ----
    warnings: list[str]
