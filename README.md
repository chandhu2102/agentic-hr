# Agentic HR

A **multi-agent HR assistant** built on **LangGraph**. A supervisor routes each
request to one of three specialists: **Recruiting**, **Helpdesk** (RAG over HR
policies) and **Onboarding**. Each specialist runs its own tool loop. All
actions go through a policy layer that adds **role-based access control**,
**human-in-the-loop approval** for sensitive actions, **bias-aware CV
screening** and a **PII-redacted audit log**.

> Sample company: *Neckar Robotics GmbH* (fictional). All people, CVs and policies are synthetic.

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full design.

```
User ─► Supervisor ─┬─► Recruiting ─┐
                    ├─► Helpdesk  ──┼─► Tool executor ─► RBAC ─► [approve?] ─► tool ─► audit log
                    ├─► Onboarding ─┘          ▲                                  │
                    └─► Respond                └──────────── results ◄────────────┘
```

## Features

| | |
|---|---|
| **Supervisor routing** | Structured-output classifier; handles follow-ups ("yes, book the first slot") |
| **Recruiting** | Explainable CV scoring (60% required skills, 20% nice-to-have, 20% experience), shortlist, outreach drafts, interview scheduling on a mock calendar |
| **Bias mitigation** | CVs are anonymised before scoring: name, contact, age/DOB, gender, nationality, marital status and photo are removed. A unit test checks that scores do **not change** when protected attributes change |
| **Helpdesk (RAG)** | Heading-aware chunking + BM25 written from scratch; answers cite their source (`Vacation Leave Policy › Carry-over`); falls back to a ticket instead of guessing |
| **Onboarding** | Role-based checklists (engineering / people / default) with due dates relative to the start date; IT and equipment requests |
| **Human-in-the-loop** | `interrupt()` before e-mails, interview bookings and candidate status changes. Approve, reject with feedback, or edit the arguments |
| **RBAC** | Employees can't reach recruiting tools and can only see their own leave and onboarding data. Roles are resolved server-side |
| **Audit log** | Every tool call is logged with actor, role, outcome and arguments with PII redacted |
| **Interfaces** | Streamlit UI, FastAPI backend and a terminal CLI |
| **Model-agnostic** | Anthropic, OpenAI or local Ollama via `init_chat_model` |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your API key / choose a model

pytest                          # 25 tests, no API key needed
streamlit run app/streamlit_app.py
# or
pip install -e .                # makes `agentic_hr` importable
python -m agentic_hr.cli --user E003
uvicorn agentic_hr.api:app --reload --app-dir src
```

Users: `E003` Lea Fischer (**HR**), `E001` Anna Keller (employee), `E005` Sofia Romano (new joiner, starts 2026-12-01).

## Demo script (≈3 min)

Act as **Lea (HR)**:
1. *"Screen candidates for J-101"* → a ranked table with matched and missing skills
2. *"Invite the top candidate to an interview with Markus (E004)"* → finds slots, drafts the email,
   then **pauses for approval** of `schedule_interview` + `send_email`
3. Reject the e-mail with the feedback *"make it more formal"* and watch the agent revise it
4. *"Onboard Sofia Romano"* → a checklist grouped by owner, plus IT and equipment requests
5. Open the **Audit log** tab

Switch to **Anna (employee)**:
6. *"Can I carry over unused vacation?"* → a grounded answer with a citation
7. *"How many vacation days does Jonas have?"* → **permission denied**
8. *"Show me the candidates for J-101"* → **permission denied**

## API

```bash
curl -X POST localhost:8000/chat -H 'X-User-Id: E003' -H 'Content-Type: application/json' \
     -d '{"thread_id":"E003:demo","message":"Screen candidates for J-102"}'
curl localhost:8000/threads/E003:demo/pending -H 'X-User-Id: E003'
curl -X POST localhost:8000/threads/E003:demo/approve -H 'X-User-Id: E003' -H 'Content-Type: application/json' \
     -d '{"decisions":{"<tool_call_id>":{"approved":true}}}'
```

## Project structure

```
src/agentic_hr/
  graph.py          LangGraph: supervisor, agents, policy-checked tool executor (interrupts)
  service.py        HRAssistant: chat / approve / pending (shared by all interfaces)
  prompts.py        system prompts
  guardrails.py     RBAC policies, sensitive-tool list, CV anonymisation, PII redaction, audit
  retrieval.py      markdown chunking + BM25
  db.py             SQLite schema and seeding
  tools/            plain-Python business logic (+ registry.py: LangChain wrappers)
  api.py, cli.py
app/streamlit_app.py
data/               jobs, employees, CVs, policies (synthetic)
tests/              unit tests + offline graph tests with a scripted fake LLM
evals/router_eval.py
```

## Design decisions

- **The LLM decides *what* to do; deterministic code does it.** Scoring, retrieval and permissions are plain Python with unit tests, so they are reproducible and auditable. The LLM routes, picks tools and writes the text.
- **Approvals happen before any side effect.** LangGraph re-runs a node from the start when it resumes. The executor therefore checks permissions (pure), then asks for **all** approvals in one interrupt, and only then executes. This prevents double-executed side effects.
- **Context compaction.** Earlier turns are passed to agents as text only. Only the current turn keeps its tool calls. This keeps prompts small and avoids sending one agent's tool calls to another agent.
- **Regulation-aware.** Recruiting AI is *high-risk* under the EU AI Act. Here the system only recommends, every decision is a human one, it explains its scores and keeps an audit trail. AGG-protected attributes are removed before scoring.

## Evaluation

- `pytest` covers scoring, anonymisation invariance, retrieval hits, RBAC, redaction, onboarding,
  and the full graph flow (approve, reject, deny) using a scripted fake LLM.
- `python evals/router_eval.py` reports supervisor routing accuracy and a confusion matrix on 17
  labelled requests, including one in German. This needs an LLM key.

## Known limitations / roadmap

- BM25 is lexical: *"work from Spain"* doesn't match *"working from abroad"* unless the agent
  rewrites the query (the prompt tells it to). **Next:** hybrid BM25 + embeddings (e.g. `bge-m3` for German).
- Skill extraction uses a vocabulary. **Next:** LLM-based extraction to structured JSON with validation.
- In-memory checkpointer: **next** `SqliteSaver` / Postgres for persistent threads.
- Mock e-mail and calendar: **next** Gmail / Google Calendar or Microsoft Graph connectors.
- LangSmith tracing, LLM-as-judge groundedness evals, a German policy corpus.
