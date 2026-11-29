import pytest

from agentic_hr import db
from agentic_hr.guardrails import (
    PermissionDenied, anonymize_cv, audit, check_permission, is_sensitive, redact_pii,
)

CV = """Name: Priya Natarajan
Email: priya.n@mail.example
Phone: +49 160 9876 5432
Date of birth: 02.08.1999
Gender: female
Nationality: Indian

2023 - present  Werkstudentin ML, AutoSense AG
Skills: Python, PyTorch
"""


def test_anonymize_removes_protected_fields():
    out = anonymize_cv(CV)
    for leaked in ("Priya", "priya.n@", "9876", "1999", "female", "Indian", "Werkstudentin"):
        assert leaked not in out
    assert "Python, PyTorch" in out
    assert "2023 - present" in out  # experience dates survive


def test_redaction_keeps_year_ranges():
    text = "Call 0711 555 1234 or mail a.b@c.de, IBAN DE89 3704 0044 0532 0130 00. Worked 2020 - 2022."
    out = redact_pii(text)
    assert "[PHONE]" in out and "[EMAIL]" in out and "[IBAN]" in out
    assert "2020 - 2022" in out


def test_rbac_blocks_employee_from_recruiting():
    with pytest.raises(PermissionDenied):
        check_permission("screen_candidates", {"job_id": "J-101"}, {"id": "E001", "role": "employee"})
    check_permission("screen_candidates", {"job_id": "J-101"}, {"id": "E003", "role": "hr"})


def test_employee_only_sees_own_leave():
    user = {"id": "E001", "role": "employee"}
    check_permission("get_leave_balance", {"employee_id": "E001"}, user)
    with pytest.raises(PermissionDenied):
        check_permission("get_leave_balance", {"employee_id": "E002"}, user)


def test_sensitive_tools():
    assert is_sensitive("send_email") and is_sensitive("update_candidate_status")
    assert not is_sensitive("search_policies")


def test_audit_log_is_redacted():
    audit({"id": "E003", "role": "hr"}, "send_email", {"to": "x.y@mail.example"}, "queued")
    row = db.one("SELECT * FROM audit_log")
    assert "x.y@mail.example" not in row["args"] and "[EMAIL]" in row["args"]
