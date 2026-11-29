"""Onboarding tools: role-based plan templates and task tracking."""
from __future__ import annotations

from datetime import date, timedelta

from .. import db

# (task, owner, offset in days relative to start date)
BASE_TEMPLATE = [
    ("Send welcome email with first-day information", "hr", -7),
    ("Create accounts (email, Slack, HR portal)", "it", -3),
    ("Prepare laptop, monitor and headset", "it", -3),
    ("Assign onboarding buddy", "manager", -3),
    ("Day 1: welcome meeting and office tour", "manager", 0),
    ("Complete GDPR and IT security training", "employee", 4),
    ("Set 30-60-90 day goals with manager", "manager", 10),
    ("Three-month probation feedback meeting", "manager", 90),
]
ROLE_EXTRAS = {
    "engineering": [("Grant GitHub and GPU cluster access", "it", -1),
                    ("Set up development environment", "employee", 2),
                    ("First code review with buddy", "employee", 14)],
    "sales": [("CRM account and training", "it", -1), ("Shadow two customer calls", "employee", 10)],
    "people": [("HRIS (Personio) access", "it", -1), ("Data protection briefing for HR data", "employee", 3)],
}
ENGINEERING_DEPTS = {"perception", "platform", "engineering"}


def _employee(employee_id: str) -> dict:
    e = db.one("SELECT * FROM employees WHERE id = ?", (employee_id,))
    if not e:
        raise ValueError(f"Unknown employee '{employee_id}'.")
    return e


def create_onboarding_plan(employee_id: str) -> dict:
    """Create the onboarding checklist for a new joiner from role templates (idempotent)."""
    e = _employee(employee_id)
    if db.one("SELECT id FROM onboarding_tasks WHERE employee_id = ?", (employee_id,)):
        return {"note": "Plan already exists.", **get_onboarding_status(employee_id)}
    dept = (e["department"] or "").lower()
    track = "engineering" if dept in ENGINEERING_DEPTS else dept
    start = date.fromisoformat(e["start_date"])
    for task, owner, offset in BASE_TEMPLATE + ROLE_EXTRAS.get(track, []):
        db.execute("INSERT INTO onboarding_tasks (employee_id, task, owner, due_date) VALUES (?,?,?,?)",
                   (employee_id, task, owner, (start + timedelta(days=offset)).isoformat()))
    return {"track": track or "default", **get_onboarding_status(employee_id)}


def request_it_account(employee_id: str, systems: list[str]) -> dict:
    _employee(employee_id)
    tid = db.execute("INSERT INTO tickets (employee_id, category, summary) VALUES (?,?,?)",
                     (employee_id, "it", f"Create accounts: {', '.join(systems)}"))
    return {"ticket_id": tid, "systems": systems, "status": "requested"}


def request_equipment(employee_id: str, items: list[str]) -> dict:
    _employee(employee_id)
    tid = db.execute("INSERT INTO tickets (employee_id, category, summary) VALUES (?,?,?)",
                     (employee_id, "it", f"Equipment: {', '.join(items)}"))
    return {"ticket_id": tid, "items": items, "status": "requested"}


def get_onboarding_status(employee_id: str) -> dict:
    tasks = db.rows("SELECT id, task, owner, due_date, status FROM onboarding_tasks "
                    "WHERE employee_id = ? ORDER BY due_date", (employee_id,))
    done = sum(t["status"] == "done" for t in tasks)
    return {"employee_id": employee_id, "progress": f"{done}/{len(tasks)}", "tasks": tasks}


def complete_task(employee_id: str, task_id: int) -> dict:
    t = db.one("SELECT id FROM onboarding_tasks WHERE id = ? AND employee_id = ?", (task_id, employee_id))
    if not t:
        raise ValueError(f"Task {task_id} not found for {employee_id}.")
    db.execute("UPDATE onboarding_tasks SET status='done' WHERE id = ?", (task_id,))
    return get_onboarding_status(employee_id)


# ------------------------------------------------------------- shared tool
def send_email(to: str, subject: str, body: str) -> dict:
    """Queue an e-mail in the outbox (demo: nothing leaves the system). SENSITIVE."""
    if "@" not in to:
        raise ValueError("Invalid recipient address.")
    mid = db.execute("INSERT INTO outbox (to_addr, subject, body) VALUES (?,?,?)", (to, subject, body))
    return {"message_id": mid, "status": "queued"}
