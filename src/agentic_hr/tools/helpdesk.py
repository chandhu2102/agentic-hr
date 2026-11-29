"""Employee helpdesk tools: grounded policy search, leave balances, tickets."""
from __future__ import annotations

from .. import db
from ..retrieval import get_index

TICKET_CATEGORIES = {"leave", "payroll", "benefits", "policy", "it", "other"}


def search_policies(query: str, k: int = 3) -> dict:
    """Search HR policy documents. Answers must cite the returned `citation`."""
    hits = get_index().search(query, k=k)
    if not hits:
        return {"results": [], "note": "No relevant policy found. Offer to create a ticket instead of guessing."}
    return {"results": [{"citation": c.citation, "source": c.source, "text": c.text, "score": round(s, 2)}
                        for c, s in hits]}


def get_leave_balance(employee_id: str) -> dict:
    e = db.one("SELECT id, name, leave_total, leave_taken FROM employees WHERE id = ?", (employee_id,))
    if not e:
        raise ValueError(f"Unknown employee '{employee_id}'.")
    return {"employee_id": e["id"], "name": e["name"], "total_days": e["leave_total"],
            "taken_days": e["leave_taken"], "remaining_days": e["leave_total"] - e["leave_taken"]}


def create_ticket(employee_id: str, category: str, summary: str) -> dict:
    category = category.lower()
    if category not in TICKET_CATEGORIES:
        category = "other"
    tid = db.execute("INSERT INTO tickets (employee_id, category, summary) VALUES (?,?,?)",
                     (employee_id, category, summary))
    return {"ticket_id": tid, "status": "open", "category": category,
            "message": "An HR colleague will follow up within 2 working days."}
