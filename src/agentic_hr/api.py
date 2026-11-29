"""FastAPI backend.  Run:  uvicorn agentic_hr.api:app --reload

Demo auth: the caller identifies with the `X-User-Id` header (e.g. E003). In production,
replace `current_user` with real authentication (OIDC/JWT) — the role is always resolved
server-side from the employee record.
"""
from __future__ import annotations

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from . import db
from .service import HRAssistant, PendingApprovalError

app = FastAPI(title="Agentic HR", version="0.1.0")
assistant = HRAssistant()


class ChatIn(BaseModel):
    thread_id: str
    message: str


class Decision(BaseModel):
    approved: bool
    feedback: str = ""
    edited_args: dict = {}


class ApproveIn(BaseModel):
    decisions: dict[str, Decision]


def current_user(x_user_id: str = Header(...)) -> dict:
    try:
        return assistant.user_from_id(x_user_id)
    except ValueError as e:
        raise HTTPException(401, str(e))


def _own_thread(thread_id: str, user: dict) -> None:
    # Threads are namespaced by user id so users cannot resume each other's conversations.
    if not thread_id.startswith(f"{user['id']}:"):
        raise HTTPException(403, "Thread ids must be prefixed with your user id, e.g. 'E001:abc'.")


@app.post("/chat")
def chat(body: ChatIn, user: dict = Depends(current_user)):
    _own_thread(body.thread_id, user)
    try:
        return assistant.chat(body.thread_id, body.message, user)
    except PendingApprovalError as e:
        raise HTTPException(409, str(e))


@app.get("/threads/{thread_id}/pending")
def pending(thread_id: str, user: dict = Depends(current_user)):
    _own_thread(thread_id, user)
    return {"pending_approval": assistant.pending(thread_id)}


@app.post("/threads/{thread_id}/approve")
def approve(thread_id: str, body: ApproveIn, user: dict = Depends(current_user)):
    _own_thread(thread_id, user)
    if user["role"] != "hr":
        raise HTTPException(403, "Only HR can approve actions.")
    try:
        return assistant.approve(thread_id, {k: v.model_dump() for k, v in body.decisions.items()})
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/audit")
def audit_log(limit: int = 50, user: dict = Depends(current_user)):
    if user["role"] != "hr":
        raise HTTPException(403, "HR only.")
    return db.rows("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))


@app.get("/outbox")
def outbox(user: dict = Depends(current_user)):
    if user["role"] != "hr":
        raise HTTPException(403, "HR only.")
    return db.rows("SELECT * FROM outbox ORDER BY id DESC")


@app.get("/health")
def health():
    return {"status": "ok"}
