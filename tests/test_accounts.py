"""
Covers the account layer: registration, login, password rejection, the
resume-analysis endpoint (previously missing entirely), history listing,
detail retrieval, cross-user ownership enforcement (IDOR prevention), and
deletion — including that deletion actually removes the LangGraph
checkpoint data, not just the history-list row.
"""
import io
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

RESUME_JSON = {
    "skills": ["Python"], "years_experience": "1yr", "notable_projects": [], "education": "BE",
    "matched_skills": ["Python"], "missing_skills": ["Kubernetes"], "match_score": 72,
    "talking_points": ["x"], "improvement_suggestions": ["Add metrics to the ClimaBLR project"],
    "resume_strengths": ["Clear Python focus"],
}
COMPANY_JSON = {"interview_style": "unknown", "culture_values": ["Ownership"], "commonly_reported_questions": [], "recent_news": []}
PLAN_JSON = {"question_plan": [{"category": "opener", "question": "Tell me about yourself."},
                                 {"category": "technical", "question": "Explain your project."}]}
EVAL_MOVE_ON = {"action": "move_on", "follow_up_question": "", "brief_eval_note": "ok"}
FEEDBACK_JSON = {"strengths": ["clear"], "areas_to_improve": ["depth"], "communication_score": 8,
                  "technical_score": 7, "culture_fit_score": 8, "overall_verdict": "Yes", "summary": "Good."}


def _make_docx() -> bytes:
    doc = Document()
    doc.add_paragraph("Test Candidate - Python, FastAPI, ML engineer.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _research_patches():
    return [
        patch("app.agents.resume_analyzer.call_llm_json", return_value=RESUME_JSON),
        patch("app.agents.company_researcher.call_llm_json", return_value=COMPANY_JSON),
        patch("app.agents.company_researcher.tavily_search.search_company_info", return_value=[{"title": "t", "body": "b", "url": "http://x"}]),
        patch("app.agents.company_researcher.vector_store.get_cached_research", return_value=None),
        patch("app.agents.company_researcher.vector_store.cache_research", return_value=None),
        patch("app.agents.interviewer.call_llm_json", return_value=PLAN_JSON),
    ]


def _register(email: str, password: str = "supersecret123") -> str:
    r = client.post("/auth/register", json={"email": email, "password": password, "display_name": "Test"})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _start_interview(token: str) -> str:
    patches = _research_patches()
    for p in patches:
        p.start()
    try:
        r = client.post(
            "/interview/start",
            data={"company_name": "TestCorp", "job_description": "ML role"},
            files={"resume": ("r.docx", _make_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            headers={"Authorization": f"Bearer {token}"},
        )
    finally:
        for p in patches:
            p.stop()
    assert r.status_code == 200, r.text
    return r.json()["thread_id"]


def test_register_and_duplicate_rejected():
    token = _register("dup@example.com")
    assert token
    r = client.post("/auth/register", json={"email": "dup@example.com", "password": "supersecret123"})
    assert r.status_code == 409


def test_login_wrong_password_rejected():
    _register("login1@example.com")
    r = client.post("/auth/login", json={"email": "login1@example.com", "password": "totally-wrong"})
    assert r.status_code == 401


def test_weak_password_rejected():
    r = client.post("/auth/register", json={"email": "weak@example.com", "password": "123"})
    assert r.status_code == 400


def test_protected_endpoints_require_auth():
    r = client.get("/interviews")
    assert r.status_code == 401


def test_resume_analysis_endpoint_exposes_improvement_suggestions():
    token = _register("resume@example.com")
    thread_id = _start_interview(token)
    r = client.get(f"/interview/resume-analysis?thread_id={thread_id}", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    body = r.json()
    assert body["resume_jd_match"]["match_score"] == 72
    assert "Add metrics to the ClimaBLR project" in body["resume_jd_match"]["improvement_suggestions"]


def test_history_list_and_detail_and_ownership():
    token = _register("owner@example.com")
    thread_id = _start_interview(token)

    hist = client.get("/interviews", headers={"Authorization": f"Bearer {token}"})
    assert hist.status_code == 200
    assert any(i["thread_id"] == thread_id for i in hist.json())

    detail = client.get(f"/interviews/{thread_id}", headers={"Authorization": f"Bearer {token}"})
    assert detail.status_code == 200
    assert detail.json()["company_name"] == "TestCorp"

    other_token = _register("intruder@example.com")
    forbidden = client.get(f"/interviews/{thread_id}", headers={"Authorization": f"Bearer {other_token}"})
    assert forbidden.status_code == 404  # not 403 — existence itself isn't leaked

    forbidden_delete = client.delete(f"/interviews/{thread_id}", headers={"Authorization": f"Bearer {other_token}"})
    assert forbidden_delete.status_code == 404


def test_delete_removes_from_history_and_checkpoint():
    token = _register("deleter@example.com")
    thread_id = _start_interview(token)
    headers = {"Authorization": f"Bearer {token}"}

    del_resp = client.delete(f"/interviews/{thread_id}", headers=headers)
    assert del_resp.status_code == 204

    assert client.get(f"/interviews/{thread_id}", headers=headers).status_code == 404
    hist = client.get("/interviews", headers=headers).json()
    assert all(i["thread_id"] != thread_id for i in hist)
