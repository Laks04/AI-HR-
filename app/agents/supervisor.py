"""
Supervisor Agent — the orchestrator that makes this a genuine multi-agent
system rather than a fixed pipeline.

Design rationale: routing is a hybrid of deterministic quality gates and a
real LLM judgment call, not "LLM decides literally everything" (which would
be slower, costlier, and less reliable for structural questions that have
an objectively correct answer) and not "everything is hardcoded" (which
would just be the old pipeline again).

- Structural stages (did resume analysis actually produce usable output?
  did research return real signal?) are gated deterministically, but the
  Supervisor can still loop back to the SAME agent for a retry — a real
  cycle in the graph, capped to avoid infinite loops or runaway LLM cost.
- The substantive, human-judgment-shaped decision — during a live
  interview, should we follow up, move to the next question, or conclude?
  — is a genuine LLM call (`interviewer.evaluate_answer`) whose output
  determines the next node. This is the part of the system that most
  needs to "actually work" dynamically, since a fixed script can't know
  in advance whether a given answer deserves a follow-up.

Every branch writes `route` — the literal next node name, or "__end__" —
which `graph.py`'s conditional edge function reads to pick where execution
goes next.
"""
from app.agents import interviewer
from app.agents.state import InterviewState
from app.logging_config import get_logger

logger = get_logger(__name__)

MAX_RESUME_RETRIES = 1
MAX_RESEARCH_RETRIES = 1
MAX_FOLLOWUPS_PER_QUESTION = 1


def _resume_quality_ok(state: InterviewState) -> bool:
    profile = state.get("resume_profile", {})
    return bool(profile.get("skills"))


def _research_has_signal(state: InterviewState) -> bool:
    brief = state.get("company_brief", {})
    return bool(brief.get("culture_values") or brief.get("commonly_reported_questions"))


def supervisor_node(state: InterviewState) -> InterviewState:
    stage = state.get("stage", "start")
    warnings = list(state.get("warnings", []))

    # ---- entry point ----
    if stage == "start":
        return {**state, "route": "resume_analyzer"}

    # ---- after resume analysis: retry once if clearly low quality ----
    if stage == "resume_analyzed":
        attempts = state.get("resume_analysis_attempts", 0)
        if not _resume_quality_ok(state) and attempts < MAX_RESUME_RETRIES:
            logger.info("supervisor_retry", node="resume_analyzer", attempt=attempts + 1)
            warnings.append("Supervisor requested a resume re-analysis (initial result looked incomplete).")
            return {**state, "route": "resume_analyzer", "resume_analysis_attempts": attempts + 1, "warnings": warnings}
        return {**state, "route": "company_researcher"}

    # ---- after company research: retry once if thin ----
    if stage == "researched":
        attempts = state.get("research_attempts", 0)
        if not _research_has_signal(state) and attempts < MAX_RESEARCH_RETRIES:
            logger.info("supervisor_retry", node="company_researcher", attempt=attempts + 1)
            warnings.append("Supervisor requested another research pass (initial search had weak signal).")
            return {**state, "route": "company_researcher", "research_attempts": attempts + 1, "warnings": warnings}
        return {**state, "route": "interviewer_planner"}

    # ---- after planning: start asking ----
    if stage == "planned":
        return {**state, "route": "ask_question"}

    # ---- after an answer is recorded: the real judgment call ----
    if stage == "answered":
        plan = state.get("question_plan", [])
        idx = state.get("current_question_index", 0)
        followups = state.get("followups_on_current", 0)
        transcript = state.get("transcript", [])
        last_question = transcript[-2]["content"] if len(transcript) >= 2 else state.get("last_question", "")
        last_answer = transcript[-1]["content"] if len(transcript) >= 1 else ""

        decision = interviewer.evaluate_answer(last_question, last_answer)
        action = decision.get("action", "move_on")

        if action == "follow_up" and followups < MAX_FOLLOWUPS_PER_QUESTION and decision.get("follow_up_question"):
            logger.info("supervisor_decision", action="follow_up", question_index=idx)
            return {
                **state,
                "route": "ask_question",
                "last_question": decision["follow_up_question"],
                "followups_on_current": followups + 1,
                "warnings": warnings,
            }

        next_idx = idx + 1
        if next_idx >= len(plan):
            logger.info("supervisor_decision", action="conclude", total_questions=len(plan))
            return {**state, "route": "feedback_generator", "current_question_index": next_idx, "warnings": warnings}

        logger.info("supervisor_decision", action="next_question", question_index=next_idx)
        return {
            **state,
            "route": "ask_question",
            "current_question_index": next_idx,
            "last_question": plan[next_idx]["question"],
            "followups_on_current": 0,
            "warnings": warnings,
        }

    # ---- terminal ----
    return {**state, "route": "__end__"}


def route_after_supervisor(state: InterviewState) -> str:
    """Conditional-edge selector LangGraph calls after every supervisor_node run."""
    return state.get("route", "__end__")
