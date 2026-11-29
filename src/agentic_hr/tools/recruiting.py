"""Recruiting tools: deterministic, explainable CV screening on anonymised CVs."""
from __future__ import annotations

import json
import re
from datetime import date, datetime, time, timedelta

from .. import db
from ..guardrails import anonymize_cv

EXTRA_SKILLS = {
    "git", "sql", "pandas", "scikit-learn", "tensorflow", "django", "bash", "tableau",
    "weights & biases", "english", "c1", "react", "java", "go",
}
VALID_STATUSES = {"new", "shortlisted", "interview", "offer", "rejected", "hired"}
WEIGHTS = {"required": 0.6, "nice_to_have": 0.2, "experience": 0.2}


# ---------------------------------------------------------------- helpers
def _job(job_id: str) -> dict:
    job = db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if not job:
        raise ValueError(f"Unknown job id '{job_id}'.")
    job["required_skills"] = json.loads(job["required_skills"])
    job["nice_to_have"] = json.loads(job["nice_to_have"])
    return job


def _skill_vocab() -> set[str]:
    vocab = set(EXTRA_SKILLS)
    for j in db.rows("SELECT required_skills, nice_to_have FROM jobs"):
        vocab |= set(json.loads(j["required_skills"])) | set(json.loads(j["nice_to_have"]))
    return vocab


def extract_skills(text: str, vocab: set[str]) -> set[str]:
    low = text.lower()
    return {s for s in vocab if re.search(rf"(?<![\w+#]){re.escape(s)}(?![\w+#])", low)}


def years_of_experience(text: str, today: date | None = None) -> float:
    """Explicit 'N years of experience' wins; otherwise union of 'YYYY - YYYY|present' ranges."""
    explicit = [int(n) for n in re.findall(r"(\d{1,2})\+?\s+years?\s+of\s+(?:\w+\s+)?experience", text, re.I)]
    if explicit:
        return float(max(explicit))
    this_year = (today or date.today()).year
    spans = []
    for start, end in re.findall(r"\b((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2}|present|heute|now)\b", text, re.I):
        e = this_year if not end[0].isdigit() else int(end)
        spans.append((int(start), max(int(start), e)))
    covered: set[int] = set()
    for s, e in spans:
        covered |= set(range(s, e))
    return float(len(covered))


def score_candidate(cv_text: str, job: dict, vocab: set[str] | None = None) -> dict:
    anon = anonymize_cv(cv_text)
    skills = extract_skills(anon, vocab or _skill_vocab())
    req, nice = set(job["required_skills"]), set(job["nice_to_have"])
    years = years_of_experience(anon)
    req_cov = len(skills & req) / len(req) if req else 1.0
    nice_cov = len(skills & nice) / len(nice) if nice else 0.0
    exp = 1.0 if job["min_years"] == 0 else min(years / job["min_years"], 1.0)
    score = WEIGHTS["required"] * req_cov + WEIGHTS["nice_to_have"] * nice_cov + WEIGHTS["experience"] * exp
    return {
        "score": round(100 * score, 1),
        "matched_required": sorted(skills & req),
        "missing_required": sorted(req - skills),
        "matched_nice_to_have": sorted(skills & nice),
        "years_experience": years,
        "meets_min_years": years >= job["min_years"],
    }


# ---------------------------------------------------------------- tools
def list_open_jobs() -> list[dict]:
    jobs = db.rows("SELECT id, title, team, location, min_years, required_skills FROM jobs WHERE status='open'")
    for j in jobs:
        j["required_skills"] = json.loads(j["required_skills"])
    return jobs


def screen_candidates(job_id: str, top_k: int = 5) -> dict:
    """Rank all candidates in the pool for a job. Scores use anonymised CVs only."""
    job, vocab = _job(job_id), _skill_vocab()
    ranked = []
    for c in db.rows("SELECT id, cv_text, status FROM candidates WHERE status != 'rejected'"):
        result = score_candidate(c["cv_text"], job, vocab)
        ranked.append({"candidate_id": c["id"], "status": c["status"], **result})
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return {
        "job": f"{job['id']} {job['title']}",
        "method": "60% required skills, 20% nice-to-have, 20% experience vs. minimum; "
                  "protected attributes removed before scoring",
        "ranking": ranked[:top_k],
    }


def get_candidate_profile(candidate_id: str) -> dict:
    """Return the anonymised CV. Contact details stay hidden until outreach is approved."""
    c = db.one("SELECT id, cv_text, status, job_id FROM candidates WHERE id = ?", (candidate_id,))
    if not c:
        raise ValueError(f"Unknown candidate '{candidate_id}'.")
    return {"candidate_id": c["id"], "status": c["status"], "job_id": c["job_id"],
            "cv_anonymised": anonymize_cv(c["cv_text"])}


def _contact_email(candidate_id: str) -> str | None:
    c = db.one("SELECT cv_text FROM candidates WHERE id = ?", (candidate_id,))
    if not c:
        return None
    m = re.search(r"^\s*e-?mail\s*:\s*(\S+)", c["cv_text"], re.I | re.M)
    return m.group(1) if m else None


def draft_outreach_email(candidate_id: str, job_id: str, tone: str = "friendly") -> dict:
    """Draft (not send) an interview invitation. Use send_email to actually send it."""
    job = _job(job_id)
    to = _contact_email(candidate_id)
    body = (
        "Hello,\n\n"
        f"thank you for your application. We enjoyed reading your profile and would like to "
        f"invite you to a first interview for the {job['title']} position in our {job['team']} team "
        f"({job['location']}).\n\n"
        "Please let us know which of the proposed time slots suits you.\n\n"
        "Best regards,\nPeople Team"
    )
    return {"to": to, "subject": f"Interview invitation – {job['title']}", "body": body, "tone": tone,
            "note": "Draft only. Call send_email to send (requires human approval)."}


def find_interview_slots(days_ahead: int = 7, start: date | None = None) -> list[str]:
    """Next free weekday slots at 10:00 and 14:00 (mock calendar backed by the interviews table)."""
    booked = {r["slot"] for r in db.rows("SELECT slot FROM interviews")}
    day, slots = (start or date.today()) + timedelta(days=1), []
    while len(slots) < 6 and day <= (start or date.today()) + timedelta(days=days_ahead + 7):
        if day.weekday() < 5:
            for t in (time(10), time(14)):
                s = datetime.combine(day, t).isoformat(timespec="minutes")
                if s not in booked:
                    slots.append(s)
        day += timedelta(days=1)
    return slots[:6]


def schedule_interview(candidate_id: str, job_id: str, slot: str, interviewer_id: str) -> dict:
    """Book an interview slot (ISO datetime, e.g. 2026-12-02T10:00). SENSITIVE."""
    _job(job_id)
    datetime.fromisoformat(slot)  # validate
    if db.one("SELECT id FROM interviews WHERE slot = ?", (slot,)):
        raise ValueError(f"Slot {slot} is already booked.")
    if db.one("SELECT id FROM interviews WHERE candidate_id = ? AND job_id = ?", (candidate_id, job_id)):
        raise ValueError(f"Candidate '{candidate_id}' already has an interview for job '{job_id}'.")
    if not db.one("SELECT id FROM employees WHERE id = ?", (interviewer_id,)):
        raise ValueError(f"Unknown interviewer '{interviewer_id}'.")
    iid = db.execute(
        "INSERT INTO interviews (candidate_id, job_id, slot, interviewer_id) VALUES (?,?,?,?)",
        (candidate_id, job_id, slot, interviewer_id),
    )
    db.execute("UPDATE candidates SET status='interview', job_id=? WHERE id=?", (job_id, candidate_id))
    return {"interview_id": iid, "candidate_id": candidate_id, "slot": slot, "interviewer_id": interviewer_id}


def update_candidate_status(candidate_id: str, status: str, reason: str) -> dict:
    """Move a candidate in the pipeline. SENSITIVE: always human-approved; a reason is required."""
    if status not in VALID_STATUSES:
        raise ValueError(f"Status must be one of {sorted(VALID_STATUSES)}.")
    if not reason.strip():
        raise ValueError("A job-related reason is required.")
    if not db.one("SELECT id FROM candidates WHERE id = ?", (candidate_id,)):
        raise ValueError(f"Unknown candidate '{candidate_id}'.")
    db.execute("UPDATE candidates SET status=? WHERE id=?", (status, candidate_id))
    return {"candidate_id": candidate_id, "status": status, "reason": reason}
