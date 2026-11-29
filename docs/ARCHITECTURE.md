# Agentic HR — Architecture

A multi-agent HR assistant built on **LangGraph**. A supervisor agent routes each
request to one of three specialist agents. Each specialist has its own tools.
Every tool call goes through a policy layer for permissions, human approval and
audit logging.

## 1. High-level flow

```mermaid
flowchart TD
    U[User: employee or HR] --> S{Supervisor<br/>structured routing}
    S -->|recruiting| R[Recruiting agent]
    S -->|helpdesk| H[Helpdesk agent]
    S -->|onboarding| O[Onboarding agent]
    S -->|respond| END1([Direct answer / end])

    R --> T[Tool executor]
    H --> T
    O --> T

    T --> P{Policy layer}
    P -->|role not allowed| DENY[ToolMessage: permission denied]
    P -->|sensitive tool| HITL[[interrupt: human approval]]
    P -->|safe tool| EXEC[Execute tool]
    HITL -->|approved| EXEC
    HITL -->|rejected| REJ[ToolMessage: rejected by reviewer]

    EXEC --> AUD[(Audit log, PII redacted)]
    EXEC --> BACK[Back to active agent]
    DENY --> BACK
    REJ --> BACK
    BACK --> R & H & O
```

The graph is a loop: **agent → tools → agent**, repeated until the agent answers
without asking for a tool. The thread state is checkpointed, so a conversation
can pause on an approval and continue later from the same point.

## 2. Agents

| Agent | Responsibility | Tools |
|---|---|---|
| **Supervisor** | Classifies the latest request and picks a specialist (`with_structured_output`) | — |
| **Recruiting** | Screens CVs against a job, ranks candidates, drafts outreach, schedules interviews | `list_open_jobs`, `screen_candidates`, `get_candidate_profile`, `draft_outreach_email`, `find_interview_slots`, `schedule_interview`*, `update_candidate_status`*, `send_email`* |
| **Helpdesk** | Answers policy questions grounded in HR documents (RAG), leave balances, tickets | `search_policies`, `get_leave_balance`, `create_ticket` |
| **Onboarding** | Builds onboarding plans from role templates and tracks progress | `create_onboarding_plan`, `request_it_account`, `request_equipment`, `get_onboarding_status`, `complete_task`, `send_email`* |

`*` = **sensitive**: the graph pauses with `interrupt()` and waits for a human
to approve or reject the action.

## 3. Guardrails (the part that makes it "HR-grade")

1. **Role-based access control.** Each tool has a set of allowed roles.
   Employees can use the helpdesk tools but not the recruiting tools. They can
   only read their *own* leave balance.
2. **Human-in-the-loop.** Actions with external effects (emails, interviews,
   candidate status changes) need approval. All approvals for one agent step
   are collected in **one** interrupt *before* any tool runs. This matters
   because LangGraph re-runs a node from the start when it resumes, so this
   order stops side effects from running twice.
3. **Bias mitigation for screening.** CVs are anonymised before scoring. Name,
   contact data, date of birth/age, gender, nationality, marital status and
   photo references are removed. The score uses only skills and experience
   and comes with a breakdown that explains it. This is in line with the
   German AGG and with the EU AI Act, which classifies recruitment AI as
   *high-risk*.
4. **Decisions stay human.** The agent can *recommend* a status change, but
   `update_candidate_status` always needs approval. There is no automated
   rejection.
5. **PII-redacted audit log.** Every tool call is logged with actor, role,
   tool, redacted arguments, outcome and timestamp. Emails, phone numbers and
   IBANs are masked.
6. **Grounded answers.** The helpdesk prompt makes the agent cite the policy
   section it used. If retrieval finds nothing, it opens a ticket instead of
   guessing.

## 4. State

```python
class HRState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user: dict            # {"id": "E001", "role": "employee" | "hr"}
    active_agent: str     # recruiting | helpdesk | onboarding | respond
```

## 5. Data layer

- **SQLite** (`stdlib sqlite3`): employees, leave, tickets, candidates,
  interviews, onboarding tasks, outbox (emails are never actually sent), audit log.
- **Documents:** `data/policies/*.md` are split into chunks by heading and
  indexed with BM25, written in pure Python with no vector DB needed. You can
  swap in embeddings later behind the same `PolicyIndex.search()` interface.
- **CVs:** `data/candidates/*.txt` and **jobs:** `data/jobs.json`.

## 6. Layers

```
api.py / streamlit_app.py   ← interfaces
service.py                  ← HRAssistant: chat(), approve(), pending()
graph.py                    ← LangGraph: supervisor, agents, tool executor
agents.py / prompts.py      ← system prompts + tool bindings
tools/registry.py           ← LangChain @tool wrappers + metadata
tools/*.py                  ← plain Python business logic (unit-tested)
guardrails.py, db.py, retrieval.py
```

Business logic is plain Python with no LLM dependency, so it is
deterministic and unit-tested. The LLM only chooses *which* tool to call and
writes the language around it.

## 7. Evaluation

- `tests/`: unit tests for tools, retrieval, anonymisation, RBAC, redaction.
- `evals/router_eval.py`: labelled requests, reports supervisor routing
  accuracy and a confusion table.

## 8. Extensions (roadmap)

- Embedding retrieval (e.g. `bge-m3`, which works well for German policy text) behind `PolicyIndex`
- Real calendar and email via Google or Microsoft connectors
- `SqliteSaver` / Postgres checkpointer for persistent threads
- LangSmith tracing; an LLM-as-judge eval for answer groundedness
- A payroll/benefits agent; German-language policies
