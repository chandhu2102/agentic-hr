"""Offline integration tests of the LangGraph flow with a scripted (fake) LLM.

No API key needed: the fake model returns pre-defined routes and tool calls, which lets us test
routing, RBAC, the human-approval interrupt and resume deterministically.
"""
import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from agentic_hr import db  # noqa: E402
from agentic_hr.graph import build_graph  # noqa: E402
from agentic_hr.service import HRAssistant  # noqa: E402

HR = {"id": "E003", "role": "hr"}
EMPLOYEE = {"id": "E001", "role": "employee"}
SLOT = "2030-01-07T10:00"


class ScriptedLLM:
    """Duck-typed stand-in for a chat model: replays routes and agent replies in order."""

    def __init__(self, routes, replies):
        self.routes, self.replies = iter(routes), iter(replies)

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: schema(next=next(self.routes), reason="scripted"))

    def bind_tools(self, tools):
        return RunnableLambda(lambda _: next(self.replies))

    def invoke(self, _):
        return next(self.replies)


def call(name, args, id_):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id_, "type": "tool_call"}])


def make(routes, replies):
    return HRAssistant(graph=build_graph(llm=ScriptedLLM(routes, replies)))


def test_interview_requires_approval_then_executes():
    hr = make(["recruiting"], [
        call("schedule_interview", {"candidate_id": "C-001", "job_id": "J-101",
                                    "slot": SLOT, "interviewer_id": "E004"}, "t1"),
        AIMessage(content="Interview booked."),
    ])
    r = hr.chat("E003:t", "Book C-001 for J-101 with Markus", HR)
    assert r["pending_approval"]["actions"][0]["tool"] == "schedule_interview"
    assert db.one("SELECT COUNT(*) n FROM interviews")["n"] == 0  # nothing happened yet

    r = hr.approve("E003:t", {"t1": {"approved": True}})
    assert r["reply"] == "Interview booked." and r["pending_approval"] is None
    assert db.one("SELECT slot FROM interviews")["slot"] == SLOT
    assert db.one("SELECT outcome FROM audit_log WHERE tool='schedule_interview'")["outcome"] == "ok (approved)"


def test_rejected_action_is_not_executed():
    hr = make(["recruiting"], [
        call("update_candidate_status", {"candidate_id": "C-004", "status": "rejected",
                                         "reason": "missing skills"}, "t2"),
        AIMessage(content="Understood, I left the status unchanged."),
    ])
    hr.chat("E003:r", "Reject C-004", HR)
    hr.approve("E003:r", {"t2": {"approved": False, "feedback": "Talk to the hiring manager first"}})
    assert db.one("SELECT status FROM candidates WHERE id='C-004'")["status"] == "new"
    assert db.one("SELECT outcome FROM audit_log WHERE tool='update_candidate_status'")["outcome"] == "rejected"


def test_employee_cannot_screen_candidates():
    hr = make(["recruiting"], [
        call("screen_candidates", {"job_id": "J-101"}, "t3"),
        AIMessage(content="Sorry, recruiting data is HR-only."),
    ])
    r = hr.chat("E001:x", "Show me candidates for J-101", EMPLOYEE)
    assert r["pending_approval"] is None
    assert db.one("SELECT outcome FROM audit_log WHERE tool='screen_candidates'")["outcome"] == "denied"


def test_helpdesk_safe_tool_runs_without_approval():
    hr = make(["helpdesk"], [
        call("get_leave_balance", {"employee_id": "E001"}, "t4"),
        AIMessage(content="You have 18 days left."),
    ])
    r = hr.chat("E001:y", "How many vacation days do I have left?", EMPLOYEE)
    assert r["agent"] == "helpdesk" and r["reply"] == "You have 18 days left."
