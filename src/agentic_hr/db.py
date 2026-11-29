"""SQLite persistence: schema, seeding from data/, and a small connection helper."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    id TEXT PRIMARY KEY, name TEXT, email TEXT, role TEXT, department TEXT,
    manager_id TEXT, start_date TEXT, leave_total INTEGER, leave_taken INTEGER
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, title TEXT, team TEXT, location TEXT, min_years INTEGER,
    required_skills TEXT, nice_to_have TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS candidates (
    id TEXT PRIMARY KEY, cv_text TEXT, status TEXT DEFAULT 'new', job_id TEXT
);
CREATE TABLE IF NOT EXISTS interviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT, job_id TEXT,
    slot TEXT, interviewer_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id TEXT, category TEXT,
    summary TEXT, status TEXT DEFAULT 'open', created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS onboarding_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id TEXT, task TEXT, owner TEXT,
    due_date TEXT, status TEXT DEFAULT 'todo'
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT, to_addr TEXT, subject TEXT, body TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
    actor_id TEXT, actor_role TEXT, tool TEXT, args TEXT, outcome TEXT
);
"""

_db_path: Path = settings.db_path


def set_db_path(path: Path | str) -> None:
    """Point the module at another database (used by tests)."""
    global _db_path
    _db_path = Path(path)


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(_db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(data_dir: Path | None = None, reset: bool = False) -> None:
    """Create tables and seed sample data (idempotent unless reset=True)."""
    data_dir = Path(data_dir or settings.data_dir)
    if reset and _db_path.exists():
        _db_path.unlink()
    with connect() as conn:
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0]:
            return  # already seeded

        for e in json.loads((data_dir / "employees.json").read_text(encoding="utf-8")):
            conn.execute(
                "INSERT INTO employees VALUES (?,?,?,?,?,?,?,?,?)",
                (e["id"], e["name"], e["email"], e["role"], e["department"],
                 e["manager_id"], e["start_date"], e["leave_total"], e["leave_taken"]),
            )
        for j in json.loads((data_dir / "jobs.json").read_text(encoding="utf-8")):
            conn.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)",
                (j["id"], j["title"], j["team"], j["location"], j["min_years"],
                 json.dumps(j["required_skills"]), json.dumps(j["nice_to_have"]), j["status"]),
            )
        for cv in sorted((data_dir / "candidates").glob("*.txt")):
            conn.execute(
                "INSERT INTO candidates (id, cv_text) VALUES (?, ?)",
                (cv.stem, cv.read_text(encoding="utf-8")),
            )


def rows(sql: str, params: tuple = ()) -> list[dict]:
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def one(sql: str, params: tuple = ()) -> dict | None:
    result = rows(sql, params)
    return result[0] if result else None


def execute(sql: str, params: tuple = ()) -> int:
    """Run a write statement and return lastrowid."""
    with connect() as conn:
        return conn.execute(sql, params).lastrowid
