from datetime import date

import pytest

from agentic_hr import db
from agentic_hr.tools import helpdesk, onboarding, recruiting
from agentic_hr.retrieval import PolicyIndex, get_index


# ------------------------------------------------------------- recruiting
def test_years_of_experience():
    assert recruiting.years_of_experience("Engineer with 4 years of experience") == 4
    text = "2018 - present Senior\n2015 - 2018 Developer"
    assert recruiting.years_of_experience(text, today=date(2026, 6, 1)) == 11


def test_screening_ranks_ml_candidates_first():
    result = recruiting.screen_candidates("J-101", top_k=3)
    top_ids = [r["candidate_id"] for r in result["ranking"]]
    assert top_ids[:2] == ["C-001", "C-002"] or set(top_ids[:2]) == {"C-001", "C-002"}
    best = result["ranking"][0]
    assert best["missing_required"] == [] and best["score"] > 80


def test_backend_job_prefers_backend_engineer():
    ranking = recruiting.screen_candidates("J-102")["ranking"]
    assert ranking[0]["candidate_id"] == "C-003"


def test_screening_is_invariant_to_protected_attributes():
    job = recruiting._job("J-101")
    base = "Python, PyTorch, Computer Vision, Docker. 3 years of experience."
    a = recruiting.score_candidate("Name: Anna\nGender: female\nAge: 52\n" + base, job)
    b = recruiting.score_candidate("Name: Ahmed\nGender: male\nNationality: Syrian\nAge: 24\n" + base, job)
    assert a == b


def test_profile_is_anonymised():
    p = recruiting.get_candidate_profile("C-003")
    assert "Schulz" not in p["cv_anonymised"] and "Age" not in p["cv_anonymised"]


def test_schedule_interview_and_double_booking():
    slot = recruiting.find_interview_slots(start=date(2026, 12, 1))[0]
    recruiting.schedule_interview("C-001", "J-101", slot, "E004")
    assert db.one("SELECT status FROM candidates WHERE id='C-001'")["status"] == "interview"
    assert slot not in recruiting.find_interview_slots(start=date(2026, 12, 1))
    with pytest.raises(ValueError):
        recruiting.schedule_interview("C-002", "J-101", slot, "E004")


def test_schedule_interview_rejects_same_candidate_same_job():
    slots = recruiting.find_interview_slots(start=date(2026, 12, 1))
    recruiting.schedule_interview("C-001", "J-101", slots[0], "E004")
    with pytest.raises(ValueError, match="already has an interview"):
        recruiting.schedule_interview("C-001", "J-101", slots[1], "E004")
    n = db.one("SELECT COUNT(*) AS n FROM interviews WHERE candidate_id='C-001' AND job_id='J-101'")["n"]
    assert n == 1


def test_status_update_requires_reason():
    with pytest.raises(ValueError):
        recruiting.update_candidate_status("C-004", "rejected", " ")


# ------------------------------------------------------------- helpdesk
@pytest.mark.parametrize("query,expected_section", [
    ("Can I carry over unused vacation days to next year?", "Carry-over"),
    ("When do I need a doctor's note when I'm sick?", "Medical certificate"),
    ("Can I work from abroad for a few weeks?", "Working from abroad"),
    ("How much is the learning budget for conferences?", "Learning budget"),
])
def test_policy_retrieval(query, expected_section):
    top = get_index().search(query, k=1)[0][0]
    assert top.section == expected_section


def test_policy_search_no_hit():
    assert helpdesk.search_policies("quantum chromodynamics lattice")["results"] == []


def test_leave_balance_and_ticket():
    assert helpdesk.get_leave_balance("E002")["remaining_days"] == 5
    t = helpdesk.create_ticket("E002", "payroll", "Missing overtime in November payslip")
    assert t["ticket_id"] >= 1


# ------------------------------------------------------------- onboarding
def test_onboarding_plan_engineering_track_and_idempotent():
    plan = onboarding.create_onboarding_plan("E005")
    assert plan["track"] == "engineering"
    assert any("GPU cluster" in t["task"] for t in plan["tasks"])
    n = len(plan["tasks"])
    again = onboarding.create_onboarding_plan("E005")
    assert len(again["tasks"]) == n
    status = onboarding.complete_task("E005", plan["tasks"][0]["id"])
    assert status["progress"] == f"1/{n}"


def test_send_email_goes_to_outbox():
    onboarding.send_email("sofia.romano@neckar-robotics.example", "Welcome!", "Hi Sofia")
    assert db.one("SELECT COUNT(*) AS n FROM outbox")["n"] == 1
