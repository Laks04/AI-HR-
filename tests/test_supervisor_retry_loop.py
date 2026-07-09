"""
Verifies the Supervisor actually loops back to a worker node on a
low-quality result (a real cycle in the graph), rather than always moving
forward — this is the behavior that distinguishes it from a fixed pipeline.
"""
import json
from unittest.mock import patch

from app.agents.graph import build_graph

EMPTY_RESUME_JSON = {
    "skills": [], "years_experience": "unknown", "notable_projects": [],
    "education": "unknown", "matched_skills": [], "missing_skills": [],
    "match_score": 0, "talking_points": [],
}
GOOD_RESUME_JSON = {
    "skills": ["Python"], "years_experience": "1 year", "notable_projects": [],
    "education": "B.E.", "matched_skills": ["Python"], "missing_skills": [],
    "match_score": 60, "talking_points": ["x"],
}
GOOD_COMPANY_JSON = {
    "interview_style": "unknown", "culture_values": ["Ownership"],
    "commonly_reported_questions": [], "recent_news": [],
}
PLAN_JSON = {"question_plan": [{"category": "opener", "question": "Tell me about yourself."}]}


def test_supervisor_retries_low_quality_resume_analysis():
    graph = build_graph()
    config = {"configurable": {"thread_id": "retry-test-thread"}}

    call_count = {"resume": 0}

    def fake_resume_call(*args, **kwargs):
        call_count["resume"] += 1
        return EMPTY_RESUME_JSON if call_count["resume"] == 1 else GOOD_RESUME_JSON

    with patch("app.agents.resume_analyzer.call_llm_json", side_effect=fake_resume_call), \
         patch("app.agents.company_researcher.call_llm_json", return_value=GOOD_COMPANY_JSON), \
         patch("app.agents.company_researcher.tavily_search.search_company_info", return_value=[{"title": "t", "body": "b", "url": "http://x"}]), \
         patch("app.agents.company_researcher.vector_store.get_cached_research", return_value=None), \
         patch("app.agents.company_researcher.vector_store.cache_research", return_value=None), \
         patch("app.agents.interviewer.call_llm_json", return_value=PLAN_JSON):

        result = graph.invoke(
            {
                "company_name": "TestCorp",
                "job_description": "ML role",
                "resume_text": "sparse resume text",
                "warnings": [],
            },
            config=config,
        )

    # The Supervisor should have invoked resume_analyzer TWICE (initial low-quality + 1 retry)
    assert call_count["resume"] == 2
    assert result["resume_profile"]["skills"] == ["Python"]
    assert any("re-analysis" in w for w in result["warnings"])
    # And still made it all the way to the first interrupt afterward
    assert "__interrupt__" in result
