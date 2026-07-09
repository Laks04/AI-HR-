"""
The actual multi-agent graph — supervisor-routed with conditional edges and
real cycles, plus a human-in-the-loop interrupt for the live interview
turns. Contrast with a fixed pipeline:

    START -> supervisor -[route]-> {resume_analyzer, company_researcher,
                                     interviewer_planner, ask_question,
                                     feedback_generator, __end__}

Every worker node returns to `supervisor` (not to the next node directly),
so the Supervisor re-evaluates state after each step and decides where to
go — including back to a node just executed (retry loops) or repeatedly to
`ask_question` for as many questions/follow-ups as the interview needs.

`ask_question` is the human-in-the-loop node: it calls `interrupt()`,
which pauses graph execution entirely and persists it via the SqliteSaver
checkpointer. The API layer resumes it later with `Command(resume=answer)`
once the real person actually answers — potentially a different HTTP
request, container, or day later, since it's on disk, not just in memory.
"""
import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from app.agents.company_researcher import company_researcher_node
from app.agents.interviewer import (
    ask_question_node,
    feedback_generator_node,
    interviewer_planner_node,
    record_answer_node,
)
from app.agents.resume_analyzer import resume_analyzer_node
from app.agents.state import InterviewState
from app.agents.supervisor import route_after_supervisor, supervisor_node
from app.config import get_settings


def build_graph():
    graph = StateGraph(InterviewState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("resume_analyzer", resume_analyzer_node)
    graph.add_node("company_researcher", company_researcher_node)
    graph.add_node("interviewer_planner", interviewer_planner_node)
    graph.add_node("ask_question", ask_question_node)
    graph.add_node("record_answer", record_answer_node)
    graph.add_node("feedback_generator", feedback_generator_node)

    graph.set_entry_point("supervisor")

    # The Supervisor's routing decision (state["route"]) determines the next
    # node at runtime — this is the actual dynamic-routing conditional edge,
    # as opposed to a hardcoded add_edge() sequence.
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "resume_analyzer": "resume_analyzer",
            "company_researcher": "company_researcher",
            "interviewer_planner": "interviewer_planner",
            "ask_question": "ask_question",
            "feedback_generator": "feedback_generator",
            "__end__": END,
        },
    )

    # Worker nodes report back to the Supervisor rather than to each other —
    # this is what allows retries/loops instead of a fixed sequence.
    graph.add_edge("resume_analyzer", "supervisor")
    graph.add_edge("company_researcher", "supervisor")
    graph.add_edge("interviewer_planner", "supervisor")

    # ask_question interrupts and, on resume, always proceeds straight to
    # record_answer (no ambiguity there — recording what was just answered
    # isn't a decision), which THEN reports back to the Supervisor for the
    # real follow-up/next/conclude judgment call.
    graph.add_edge("ask_question", "record_answer")
    graph.add_edge("record_answer", "supervisor")

    graph.add_edge("feedback_generator", END)

    settings = get_settings()
    os.makedirs(os.path.dirname(settings.SQLITE_CHECKPOINT_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(settings.SQLITE_CHECKPOINT_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    checkpointer = SqliteSaver(conn)

    return graph.compile(checkpointer=checkpointer)


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
