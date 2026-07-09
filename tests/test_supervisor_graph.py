"""
End-to-end test of the supervisor-routed graph, including the real
interrupt/resume human-in-the-loop mechanism. Mocks the LLM, Tavily search,
and Weaviate cache so it runs with zero API keys / network / Docker.
"""
import json
from unittest.mock import patch

from langgraph.types import Command

from app.agents.graph import build_graph

RESUME_JSON = json.dumps({
    "skills": ["Python", "scikit-learn", "FastAPI"],
    "years_experience": "0-1 years",
    "notable_projects": [{"name": "ClimaBLR", "summary": "Rain prediction app", "tech": ["RandomForest"]}],
    "education": "B.E. Computer Engineering",
    "matched_skills": ["Python", "FastAPI"],
    "missing_skills": ["Kubernetes"],
    "match_score": 78,
    "talking_points": ["Deep dive on ClimaBLR's model tuning"],
})

COMPANY_JSON = json.dumps({
    "interview_style": "2 technical rounds + 1 culture-fit round",
    "culture_values": ["Ownership", "Bias for action"],
    "commonly_reported_questions": ["Tell me about a time you owned a project end to end."],
    "recent_news": [],
})

PLAN_JSON = json.dumps({
    "question_plan": [
        {"category": "opener", "question": "Tell me about yourself."},
        {"category": "technical", "question": "Walk me through ClimaBLR's model choice."},
    ]
})

EVAL_MOVE_ON = {"action": "move_on", "follow_up_question": "", "brief_eval_note": "solid"}
EVAL_FOLLOW_UP = {"action": "follow_up", "follow_up_question": "What metric did you optimize for?", "brief_eval_note": "vague"}

FEEDBACK_JSON = json.dumps({
    "strengths": ["Clear communication"],
    "areas_to_improve": ["More quantified impact"],
    "communication_score": 8,
    "technical_score": 7,
    "culture_fit_score": 8,
    "overall_verdict": "Yes",
    "summary": "Solid candidate overall.",
})


def _patches():
    return [
        patch("app.agents.resume_analyzer.call_llm_json", return_value=json.loads(RESUME_JSON)),
        patch("app.agents.company_researcher.call_llm_json", return_value=json.loads(COMPANY_JSON)),
        patch("app.agents.company_researcher.tavily_search.search_company_info", return_value=[{"title": "t", "body": "b", "url": "http://x"}]),
        patch("app.agents.company_researcher.vector_store.get_cached_research", return_value=None),
        patch("app.agents.company_researcher.vector_store.cache_research", return_value=None),
        patch("app.agents.interviewer.call_llm_json", return_value=json.loads(PLAN_JSON)),
    ]


def test_supervisor_graph_with_real_interrupts():
    graph = build_graph()
    thread_id = "test-thread-1"
    config = {"configurable": {"thread_id": thread_id}}

    patches = _patches()
    for p in patches:
        p.start()
    try:
        result = graph.invoke(
            {
                "company_name": "TestCorp",
                "job_description": "Looking for a Python/ML engineer.",
                "resume_text": "Lakshitha Loganathan - Python, FastAPI, ClimaBLR project.",
                "warnings": [],
            },
            config=config,
        )
    finally:
        for p in patches:
            p.stop()

    # Graph should have paused at the first ask_question interrupt
    assert "__interrupt__" in result
    first_interrupt = result["__interrupt__"][0]
    assert first_interrupt.value["question"] == "Tell me about yourself."

    # Resume with the candidate's answer -> supervisor decides move_on (mocked) -> next question
    with patch("app.agents.interviewer.call_llm_json", return_value=EVAL_MOVE_ON):
        result = graph.invoke(Command(resume="I'm a final-year CS student focused on ML."), config=config)
    assert "__interrupt__" in result
    second_interrupt = result["__interrupt__"][0]
    assert second_interrupt.value["question"] == "Walk me through ClimaBLR's model choice."

    # This time supervisor decides to follow up (mocked) -> same "question slot", new follow-up text
    with patch("app.agents.interviewer.call_llm_json", return_value=EVAL_FOLLOW_UP):
        result = graph.invoke(Command(resume="I used RandomForest."), config=config)
    assert "__interrupt__" in result
    followup_interrupt = result["__interrupt__"][0]
    assert followup_interrupt.value["question"] == "What metric did you optimize for?"

    # Answer the follow-up -> capped at MAX_FOLLOWUPS_PER_QUESTION=1, so the
    # supervisor must move on regardless of the mocked "follow_up" action,
    # the plan is now exhausted -> feedback_generator -> END
    with patch("app.agents.interviewer.call_llm_json", side_effect=[EVAL_FOLLOW_UP, json.loads(FEEDBACK_JSON)]):
        final_result = graph.invoke(Command(resume="I optimized for recall on rainy days."), config=config)

    assert "__interrupt__" not in final_result
    assert final_result["interview_complete"] is True
    assert final_result["final_feedback"]["overall_verdict"] == "Yes"
    assert len(final_result["transcript"]) == 6  # 3 Q + 3 A (opener, technical, its follow-up)
