"""Plain-Python tool registry (no LLM dependency). LangChain wrappers live in `registry.py`."""
from __future__ import annotations

from typing import Callable

from . import helpdesk, onboarding, recruiting

FUNCTIONS: dict[str, Callable] = {
    f.__name__: f
    for f in (
        recruiting.list_open_jobs, recruiting.screen_candidates, recruiting.get_candidate_profile,
        recruiting.draft_outreach_email, recruiting.find_interview_slots, recruiting.schedule_interview,
        recruiting.update_candidate_status,
        helpdesk.search_policies, helpdesk.get_leave_balance, helpdesk.create_ticket,
        onboarding.create_onboarding_plan, onboarding.request_it_account, onboarding.request_equipment,
        onboarding.get_onboarding_status, onboarding.complete_task, onboarding.send_email,
    )
}

AGENT_TOOLSETS: dict[str, list[str]] = {
    "recruiting": ["list_open_jobs", "screen_candidates", "get_candidate_profile", "draft_outreach_email",
                   "find_interview_slots", "schedule_interview", "update_candidate_status", "send_email"],
    "helpdesk": ["search_policies", "get_leave_balance", "create_ticket"],
    "onboarding": ["create_onboarding_plan", "request_it_account", "request_equipment",
                   "get_onboarding_status", "complete_task", "send_email"],
}
