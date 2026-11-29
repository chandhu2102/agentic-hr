"""Streamlit demo UI.  Run:  streamlit run app/streamlit_app.py"""
import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_hr import db  # noqa: E402
from agentic_hr.service import HRAssistant  # noqa: E402

st.set_page_config(page_title="Agentic HR", page_icon="🧑‍💼", layout="wide")


@st.cache_resource
def get_assistant() -> HRAssistant:
    return HRAssistant()


hr = get_assistant()
AGENT_BADGE = {"recruiting": "🎯 Recruiting", "helpdesk": "📚 Helpdesk",
               "onboarding": "🚀 Onboarding", "respond": "💬 Assistant"}

# ---------------------------------------------------------------- sidebar
employees = db.rows("SELECT id, name, role FROM employees ORDER BY id")
labels = {f"{e['name']} — {e['role']} ({e['id']})": e["id"] for e in employees}
with st.sidebar:
    st.title("Agentic HR")
    choice = st.selectbox("Act as", list(labels), index=2)
    user = hr.user_from_id(labels[choice])
    key = f"thread_{user['id']}"
    new_conversation = st.button("New conversation")
    if key not in st.session_state or new_conversation:
        st.session_state[key] = f"{user['id']}:{uuid.uuid4().hex[:8]}"
        st.session_state[f"log_{user['id']}"] = []
    thread = st.session_state[key]
    log = st.session_state[f"log_{user['id']}"]
    st.caption(f"Thread `{thread}`")
    st.markdown("**Try:**\n"
                "- *Screen candidates for J-101*\n"
                "- *Invite the top one to an interview with E004*\n"
                "- *Can I carry over vacation days?*\n"
                "- *How many vacation days do I have left?*\n"
                "- *Onboard Sofia Romano (E005)*")

chat_tab, audit_tab, outbox_tab = st.tabs(["Chat", "Audit log", "Outbox"])


def show(result: dict) -> None:
    log.append(("assistant", result["reply"], result.get("agent")))


# ---------------------------------------------------------------- chat
with chat_tab:
    for role, text, agent in log:
        with st.chat_message(role):
            if agent:
                st.caption(AGENT_BADGE.get(agent, agent))
            st.markdown(text)

    pending = hr.pending(thread)
    if pending:
        with st.container(border=True):
            st.warning(f"Approval needed — the {pending['agent']} agent wants to:")
            decisions = {}
            for a in pending["actions"]:
                st.markdown(f"**{a['tool']}**")
                st.code(json.dumps(a["args"], indent=2, ensure_ascii=False), language="json")
                approved = st.toggle("Approve", key=f"ok_{a['id']}", value=True)
                feedback = st.text_input("Feedback if rejected", key=f"fb_{a['id']}")
                decisions[a["id"]] = {"approved": approved, "feedback": feedback}
            if st.button("Submit decision", type="primary", disabled=user["role"] != "hr"):
                with st.spinner("Executing…"):
                    show(hr.approve(thread, decisions))
                st.rerun()

    if prompt := st.chat_input("Ask HR…", disabled=bool(pending)):
        log.append(("user", prompt, None))
        with st.spinner("Thinking…"):
            show(hr.chat(thread, prompt, user))
        st.rerun()

# ---------------------------------------------------------------- admin views
with audit_tab:
    if user["role"] == "hr":
        audit = pd.DataFrame(db.rows("SELECT * FROM audit_log ORDER BY id DESC LIMIT 200"))
        st.dataframe(audit.rename(columns={"ts": "ts (UTC)"}), width="stretch")
    else:
        st.info("HR only.")

with outbox_tab:
    if user["role"] == "hr":
        st.dataframe(pd.DataFrame(db.rows("SELECT * FROM outbox ORDER BY id DESC")), width="stretch")
    else:
        st.info("HR only.")
