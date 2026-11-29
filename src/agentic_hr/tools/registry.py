"""LangChain tool wrappers around the plain functions, with LLM-facing descriptions."""
from __future__ import annotations

from langchain_core.tools import StructuredTool

from ..guardrails import is_sensitive
from . import AGENT_TOOLSETS, FUNCTIONS

DESCRIPTIONS = {
    "list_open_jobs": "List open positions with required skills.",
    "screen_candidates": "Rank candidates in the pool for a job id (e.g. 'J-101'). Returns an explainable "
                         "score breakdown computed on anonymised CVs.",
    "get_candidate_profile": "Get one candidate's anonymised CV by candidate id (e.g. 'C-002').",
    "draft_outreach_email": "Draft an interview invitation for a candidate and job. Does NOT send.",
    "find_interview_slots": "List free interview slots (ISO datetimes) in the coming days.",
    "schedule_interview": "Book an interview: candidate_id, job_id, slot (ISO datetime), interviewer_id "
                          "(employee id). Requires human approval.",
    "update_candidate_status": "Set a candidate's pipeline status (shortlisted, interview, offer, rejected, "
                               "hired) with a job-related reason. Requires human approval.",
    "search_policies": "Search the company's HR policy documents. Always use before answering policy questions.",
    "get_leave_balance": "Get vacation days total/taken/remaining for an employee id.",
    "create_ticket": "Open an HR ticket (category: leave, payroll, benefits, policy, it, other) when a "
                     "question cannot be answered from policies or needs a human.",
    "create_onboarding_plan": "Create the onboarding checklist for a new joiner (employee id).",
    "request_it_account": "Request IT accounts for an employee, e.g. systems=['email','slack','github'].",
    "request_equipment": "Request equipment for an employee, e.g. items=['laptop','monitor'].",
    "get_onboarding_status": "Show onboarding tasks and progress for an employee id.",
    "complete_task": "Mark an onboarding task as done (employee_id, task_id).",
    "send_email": "Send an e-mail (to, subject, body). Requires human approval.",
}


def _make(name: str) -> StructuredTool:
    desc = DESCRIPTIONS[name] + (" [SENSITIVE]" if is_sensitive(name) else "")
    return StructuredTool.from_function(func=FUNCTIONS[name], name=name, description=desc)


TOOLS: dict[str, StructuredTool] = {name: _make(name) for name in FUNCTIONS}


def tools_for(agent: str) -> list[StructuredTool]:
    return [TOOLS[n] for n in AGENT_TOOLSETS[agent]]
