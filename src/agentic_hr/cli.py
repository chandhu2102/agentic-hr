"""Terminal chat.  Run:  python -m agentic_hr.cli --user E003"""
from __future__ import annotations

import argparse
import json
import uuid

from .service import HRAssistant


def ask_approvals(pending: dict) -> dict:
    decisions = {}
    print(f"\n⚠  The {pending['agent']} agent wants to perform {len(pending['actions'])} sensitive action(s):")
    for a in pending["actions"]:
        print(f"\n  • {a['tool']}\n" + json.dumps(a["args"], indent=4, ensure_ascii=False))
        ok = input("  Approve? [y/N] ").strip().lower() == "y"
        feedback = "" if ok else input("  Feedback for the agent (optional): ").strip()
        decisions[a["id"]] = {"approved": ok, "feedback": feedback}
    return decisions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="E003", help="Employee id to act as (E003 = HR)")
    args = parser.parse_args()

    hr = HRAssistant()
    user = hr.user_from_id(args.user)
    thread = f"{user['id']}:{uuid.uuid4().hex[:8]}"
    print(f"Agentic HR — logged in as {user['name']} ({user['role']}). Type 'exit' to quit.\n")

    while True:
        msg = input("you › ").strip()
        if msg.lower() in {"exit", "quit"}:
            break
        if not msg:
            continue
        result = hr.chat(thread, msg, user)
        while result["pending_approval"]:
            if result["reply"]:
                print(f"\n[{result['agent']}] {result['reply']}")
            result = hr.approve(thread, ask_approvals(result["pending_approval"]))
        print(f"\n[{result['agent']}] {result['reply']}\n")


if __name__ == "__main__":
    main()
