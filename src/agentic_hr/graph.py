"""LangGraph wiring: supervisor -> specialist agent <-> policy-checked tool executor."""
from __future__ import annotations

import json
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from .config import settings
from .guardrails import PermissionDenied, audit, check_permission, is_sensitive
from .prompts import agent_prompt, respond_prompt, supervisor_prompt
from .tools import AGENT_TOOLSETS
from .tools.registry import TOOLS, tools_for

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:  # older langgraph
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

AGENTS = tuple(AGENT_TOOLSETS)  # ("recruiting", "helpdesk", "onboarding")


class HRState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user: dict           # {"id": "E003", "role": "hr"}
    active_agent: str    # recruiting | helpdesk | onboarding | respond
    route_reason: str
    steps: int


class Route(BaseModel):
    next: Literal["recruiting", "helpdesk", "onboarding", "respond"] = Field(
        description="Specialist that should handle the latest user message")
    reason: str = Field(description="One-sentence justification")


# ------------------------------------------------------------------ helpers
def text_of(msg: AnyMessage) -> str:
    """Plain text of a message (handles providers that return content blocks)."""
    if isinstance(msg.content, str):
        return msg.content
    return "".join(b.get("text", "") for b in msg.content if isinstance(b, dict))


def transcript(messages: list[AnyMessage], last_n: int = 8) -> str:
    """Human/assistant text only. Used for routing so no dangling tool calls reach the model."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {text_of(m)}")
        elif isinstance(m, AIMessage) and not m.tool_calls and text_of(m):
            lines.append(f"Assistant: {text_of(m)}")
    return "\n".join(lines[-last_n:])


def agent_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Earlier turns compacted to text; the current turn kept verbatim (incl. tool calls).

    This keeps context small and avoids sending tool calls that belong to another agent's tools.
    """
    human_idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    cut = human_idx[-1] if human_idx else 0
    earlier = [m for m in messages[:cut]
               if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls and text_of(m))]
    return earlier + list(messages[cut:])


def get_llm() -> BaseChatModel:
    from langchain.chat_models import init_chat_model

    kwargs = {} if settings.temperature is None else {"temperature": settings.temperature}
    return init_chat_model(settings.model, **kwargs)


# ------------------------------------------------------------------- graph
def build_graph(llm: BaseChatModel | None = None, checkpointer=None):
    llm = llm or get_llm()
    router = llm.with_structured_output(Route)
    bound = {name: llm.bind_tools(tools_for(name)) for name in AGENTS}

    def supervisor(state: HRState) -> dict:
        route: Route = router.invoke([
            SystemMessage(supervisor_prompt(state["user"])),
            HumanMessage(f"Conversation so far:\n{transcript(state['messages'])}"),
        ])
        return {"active_agent": route.next, "route_reason": route.reason, "steps": 0}

    def respond(state: HRState) -> dict:
        ai = llm.invoke([
            SystemMessage(respond_prompt(state["user"])),
            HumanMessage(transcript(state["messages"])),
        ])
        return {"messages": [AIMessage(content=text_of(ai))]}

    def make_agent(name: str):
        def agent(state: HRState) -> dict:
            steps = state.get("steps", 0)
            msgs = [SystemMessage(agent_prompt(name, state["user"]))] + agent_history(state["messages"])
            if steps >= settings.max_agent_steps:
                msgs.append(HumanMessage("[system] Step limit reached. Do not call tools. Summarise what "
                                         "was done and what is still open."))
            ai = bound[name].invoke(msgs)
            if steps >= settings.max_agent_steps and ai.tool_calls:
                ai = AIMessage(content=text_of(ai) or "I reached my step limit; please narrow the request.")
            return {"messages": [ai], "steps": steps + 1}

        agent.__name__ = name
        return agent

    def tools(state: HRState) -> dict:
        """Execute tool calls with RBAC, one batched human approval for sensitive calls, and auditing.

        On resume LangGraph re-runs this node from the top, so everything before `interrupt()`
        must be side-effect free. Permission checks are pure; execution happens only after it.
        """
        user, calls = state["user"], state["messages"][-1].tool_calls
        denied: dict[str, str] = {}
        needs_approval = []
        for c in calls:
            try:
                check_permission(c["name"], c["args"], user)
                if is_sensitive(c["name"]):
                    needs_approval.append({"id": c["id"], "tool": c["name"], "args": c["args"]})
            except PermissionDenied as e:
                denied[c["id"]] = str(e)

        decisions: dict = {}
        if needs_approval:
            # Resume with: {tool_call_id: {"approved": bool, "feedback": str, "edited_args": {...}}}
            decisions = interrupt({"type": "approval_request", "agent": state["active_agent"],
                                   "actions": needs_approval}) or {}

        results = []
        for c in calls:
            name, args = c["name"], dict(c["args"])
            if c["id"] in denied:
                content = f"PERMISSION DENIED: {denied[c['id']]}"
                audit(user, name, args, "denied")
            else:
                content = None
                if is_sensitive(name):
                    d = decisions.get(c["id"], {})
                    d = d if isinstance(d, dict) else {"approved": bool(d)}
                    if not d.get("approved"):
                        content = f"REJECTED by human reviewer. Feedback: {d.get('feedback') or 'none'}"
                        audit(user, name, args, "rejected")
                    else:
                        args.update(d.get("edited_args") or {})
                if content is None:
                    try:
                        check_permission(name, args, user)  # edited args are re-checked
                        out = TOOLS[name].invoke(args)
                        content = json.dumps(out, ensure_ascii=False, default=str)
                        audit(user, name, args, "ok" + (" (approved)" if is_sensitive(name) else ""))
                    except Exception as e:  # tool errors go back to the agent, which can recover
                        content = f"ERROR: {e}"
                        audit(user, name, args, f"error: {e}")
            results.append(ToolMessage(content=content, tool_call_id=c["id"], name=name))
        return {"messages": results}

    def after_agent(state: HRState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    g = StateGraph(HRState)
    g.add_node("supervisor", supervisor)
    g.add_node("respond", respond)
    g.add_node("tools", tools)
    for name in AGENTS:
        g.add_node(name, make_agent(name))
        g.add_conditional_edges(name, after_agent, {"tools": "tools", END: END})

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["active_agent"],
                            {**{a: a for a in AGENTS}, "respond": "respond"})
    g.add_conditional_edges("tools", lambda s: s["active_agent"], {a: a for a in AGENTS})
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
