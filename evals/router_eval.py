"""Supervisor routing accuracy on a labelled set (needs a configured LLM).

Run:  python evals/router_eval.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from agentic_hr.graph import Route, get_llm  # noqa: E402
from agentic_hr.prompts import supervisor_prompt  # noqa: E402

CASES = [
    ("Rank the candidates for the ML Engineer role", "recruiting"),
    ("Which jobs are open right now?", "recruiting"),
    ("Schedule an interview with C-003 next Tuesday", "recruiting"),
    ("Draft an invitation email for the best backend candidate", "recruiting"),
    ("Can I carry over my vacation days to next year?", "helpdesk"),
    ("How many days of leave do I have left?", "helpdesk"),
    ("Do I need a doctor's note if I'm sick for two days?", "helpdesk"),
    ("Is first class train travel reimbursed?", "helpdesk"),
    ("My payslip is missing overtime, who do I talk to?", "helpdesk"),
    ("Kann ich zwei Wochen aus Italien arbeiten?", "helpdesk"),
    ("Sofia starts on Monday, prepare her onboarding", "onboarding"),
    ("Order a laptop and monitor for E005", "onboarding"),
    ("What is still open in my onboarding checklist?", "onboarding"),
    ("Send a welcome email to our new joiner", "onboarding"),
    ("Hi! What can you do?", "respond"),
    ("Thanks, that's all", "respond"),
    ("What's the weather in Tübingen?", "respond"),
]


def main() -> None:
    router = get_llm().with_structured_output(Route)
    user = {"id": "E003", "role": "hr"}
    confusion, errors = Counter(), []
    for text, gold in CASES:
        pred = router.invoke([SystemMessage(supervisor_prompt(user)),
                              HumanMessage(f"Conversation so far:\nUser: {text}")]).next
        confusion[(gold, pred)] += 1
        if pred != gold:
            errors.append((text, gold, pred))
    acc = 1 - len(errors) / len(CASES)
    print(f"Routing accuracy: {acc:.0%} ({len(CASES) - len(errors)}/{len(CASES)})")
    for text, gold, pred in errors:
        print(f"  ✗ {text!r}: expected {gold}, got {pred}")
    labels = ["recruiting", "helpdesk", "onboarding", "respond"]
    print("\ngold \\ pred  " + "  ".join(f"{l[:5]:>5}" for l in labels))
    for g in labels:
        print(f"{g:<12} " + "  ".join(f"{confusion[(g, p)]:>5}" for p in labels))


if __name__ == "__main__":
    main()
