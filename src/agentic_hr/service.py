"""HRAssistant: thin application service shared by the API, the Streamlit UI and the CLI."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from . import db
from .graph import build_graph, text_of


class PendingApprovalError(RuntimeError):
    pass


class HRAssistant:
    def __init__(self, graph=None):
        db.init_db()
        self.graph = graph or build_graph()

    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

    @staticmethod
    def user_from_id(employee_id: str) -> dict:
        """Resolve role server-side; never trust a role sent by the client."""
        e = db.one("SELECT id, name, role FROM employees WHERE id = ?", (employee_id,))
        if not e:
            raise ValueError(f"Unknown user '{employee_id}'.")
        return e

    def pending(self, thread_id: str) -> dict | None:
        snapshot = self.graph.get_state(self._cfg(thread_id))
        for task in snapshot.tasks:
            if task.interrupts:
                return task.interrupts[0].value
        return None

    def chat(self, thread_id: str, message: str, user: dict) -> dict:
        if self.pending(thread_id):
            raise PendingApprovalError("Resolve the pending approval before sending a new message.")
        state = self.graph.invoke({"messages": [HumanMessage(message)], "user": user}, self._cfg(thread_id))
        return self._result(thread_id, state)

    def approve(self, thread_id: str, decisions: dict) -> dict:
        """decisions: {tool_call_id: {"approved": bool, "feedback": str, "edited_args": dict}}"""
        if not self.pending(thread_id):
            raise ValueError("Nothing is waiting for approval in this thread.")
        state = self.graph.invoke(Command(resume=decisions), self._cfg(thread_id))
        return self._result(thread_id, state)

    def _result(self, thread_id: str, state: dict) -> dict:
        reply = ""
        for m in reversed(state["messages"]):  # only look inside the current turn
            if isinstance(m, HumanMessage):
                break
            if isinstance(m, AIMessage) and text_of(m):
                reply = text_of(m)
                break
        return {
            "thread_id": thread_id,
            "agent": state.get("active_agent"),
            "route_reason": state.get("route_reason"),
            "reply": reply,
            "pending_approval": self.pending(thread_id),
        }
