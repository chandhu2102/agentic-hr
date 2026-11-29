"""Guardrails: PII redaction, CV anonymisation, role-based tool policy and audit logging."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import db

# --------------------------------------------------------------------------- PII
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Phone numbers start with "+" or a leading 0 (German style); requiring that keeps
# year ranges such as "2020 - 2022" from being mistaken for phone numbers.
PHONE_RE = re.compile(r"(?<![\w+])(?:\+|0)\d[\d\s/()-]{6,}\d(?!\w)")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")


def _mask_phone(match: re.Match) -> str:
    digits = sum(c.isdigit() for c in match.group())
    return "[PHONE]" if digits >= 8 else match.group()


def redact_pii(text: str) -> str:
    """Mask e-mail addresses, IBANs and phone numbers (for logs, not for business data)."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = IBAN_RE.sub("[IBAN]", text)
    text = PHONE_RE.sub(_mask_phone, text)
    return text


# ---------------------------------------------------------------- anonymisation
# Fields that must not influence screening (AGG §1: ethnic origin, gender, religion,
# disability, age, sexual identity), plus direct identifiers.
PROTECTED_FIELDS = (
    "name", "email", "e-mail", "phone", "mobile", "address", "date of birth", "birthday",
    "dob", "age", "gender", "sex", "nationality", "citizenship", "marital status",
    "religion", "photo", "picture", "children",
)
_FIELD_RE = re.compile(
    r"^\s*(?:" + "|".join(re.escape(f) for f in PROTECTED_FIELDS) + r")\s*:.*$",
    re.IGNORECASE | re.MULTILINE,
)
# Gendered job titles / salutations -> neutral form, so wording cannot leak gender.
GENDERED_TERMS = {
    re.compile(r"\bWerkstudentin\b"): "Werkstudent",
    re.compile(r"\b(?:Mr|Mrs|Ms|Herr|Frau)\.?\s+(?=[A-Z])"): "",
}


def anonymize_cv(cv_text: str) -> str:
    """Strip identifying / protected header fields and residual PII from a CV."""
    text = _FIELD_RE.sub("", cv_text)
    for pattern, replacement in GENDERED_TERMS.items():
        text = pattern.sub(replacement, text)
    text = redact_pii(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ------------------------------------------------------------------ tool policy
@dataclass(frozen=True)
class ToolPolicy:
    roles: frozenset[str]
    sensitive: bool = False  # requires human approval before execution


EVERYONE = frozenset({"employee", "hr"})
HR_ONLY = frozenset({"hr"})

TOOL_POLICIES: dict[str, ToolPolicy] = {
    # recruiting
    "list_open_jobs": ToolPolicy(EVERYONE),
    "screen_candidates": ToolPolicy(HR_ONLY),
    "get_candidate_profile": ToolPolicy(HR_ONLY),
    "draft_outreach_email": ToolPolicy(HR_ONLY),
    "find_interview_slots": ToolPolicy(HR_ONLY),
    "schedule_interview": ToolPolicy(HR_ONLY, sensitive=True),
    "update_candidate_status": ToolPolicy(HR_ONLY, sensitive=True),
    # helpdesk
    "search_policies": ToolPolicy(EVERYONE),
    "get_leave_balance": ToolPolicy(EVERYONE),
    "create_ticket": ToolPolicy(EVERYONE),
    # onboarding
    "create_onboarding_plan": ToolPolicy(HR_ONLY),
    "request_it_account": ToolPolicy(HR_ONLY),
    "request_equipment": ToolPolicy(HR_ONLY),
    "get_onboarding_status": ToolPolicy(EVERYONE),
    "complete_task": ToolPolicy(EVERYONE),
    # shared
    "send_email": ToolPolicy(HR_ONLY, sensitive=True),
}


class PermissionDenied(Exception):
    pass


def check_permission(tool: str, args: dict, user: dict) -> None:
    """Raise PermissionDenied if `user` may not call `tool` with `args`."""
    policy = TOOL_POLICIES.get(tool)
    if policy is None:
        raise PermissionDenied(f"Unknown tool '{tool}'.")
    role = user.get("role", "employee")
    if role not in policy.roles:
        raise PermissionDenied(f"Role '{role}' is not allowed to use '{tool}'.")
    # Row-level rules: employees only see their own personal data.
    if role == "employee" and tool in {"get_leave_balance", "get_onboarding_status", "complete_task"}:
        target = args.get("employee_id")
        if target and target != user.get("id"):
            raise PermissionDenied("Employees can only access their own records.")


def is_sensitive(tool: str) -> bool:
    policy = TOOL_POLICIES.get(tool)
    return bool(policy and policy.sensitive)


def audit(user: dict, tool: str, args: dict, outcome: str) -> None:
    db.execute(
        "INSERT INTO audit_log (actor_id, actor_role, tool, args, outcome) VALUES (?,?,?,?,?)",
        (user.get("id"), user.get("role"), tool,
         redact_pii(json.dumps(args, ensure_ascii=False)), redact_pii(outcome)[:500]),
    )
