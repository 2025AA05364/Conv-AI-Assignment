"""ServiceMate — Streamlit Chatbot Interface.

Launch:
    streamlit run streamlit_app.py

On BITS Prayogshala (JupyterLab terminal):
    cd /path/to/Conv-AI-Assignment
    streamlit run streamlit_app.py --server.port 8501 --server.headless true
    # Then open: https://<prayogshala-host>/proxy/8501/
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import date

# ── package path ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
SRC  = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# ── hardcoded credentials ────────────────────────────────────────────────────
os.environ.setdefault("GEMINI_API_KEY", "AQ.Ab8RN6KKv6ClZaE4MpUZSL6aB6W_0Y2SufoOQmzUNT4RE9JTYQ")
os.environ.setdefault("GEMINI_MODEL",   "gemini-1.5-flash")
os.environ.setdefault("SERVICEMATE_LLM", "mock")   # switch to "gemini" once a valid AIzaSy... key is available

import streamlit as st

# ── page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="ServiceMate — Office Facilities Desk",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Chat bubbles */
.user-bubble {
    background: #0066cc;
    color: white;
    padding: 10px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 6px 0 6px 20%;
    display: inline-block;
    max-width: 80%;
    float: right;
    clear: both;
    font-size: 15px;
}
.bot-bubble {
    background: #f0f2f6;
    color: #1a1a2e;
    padding: 10px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 6px 20% 6px 0;
    display: inline-block;
    max-width: 80%;
    float: left;
    clear: both;
    font-size: 15px;
}
.chat-container {
    min-height: 400px;
    overflow-y: auto;
    padding: 10px 0;
}
.msg-row { overflow: hidden; margin-bottom: 4px; }
.timestamp { font-size: 11px; color: #888; margin-top: 2px; clear: both; }
.info-badge {
    background: #e8f4fd;
    border: 1px solid #bee3f8;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)


# ── helpers ──────────────────────────────────────────────────────────────────
@st.cache_resource
def _get_db_conn():
    from servicemate.db.database import get_conn, ensure_seeded
    ensure_seeded()
    return get_conn()


def _member_name(conn, member_id: str) -> str:
    row = conn.execute(
        "SELECT name FROM members WHERE member_id=?", (member_id,)
    ).fetchone()
    return row["name"] if row else member_id


def _make_session_key(member_id: str, session_date: str, backend: str) -> str:
    return f"{member_id}|{session_date}|{backend}"


def _get_or_create_agent(member_id: str, session_date: str, backend: str):
    """Return a cached agent; rebuild if the session params change."""
    key = _make_session_key(member_id, session_date, backend)
    if st.session_state.get("agent_key") != key:
        from servicemate.app import start_session
        conn = _get_db_conn()
        agent = start_session(
            member_id=member_id,
            session_date=session_date,
            backend=backend,
            conn=conn,
        )
        st.session_state["agent"] = agent
        st.session_state["agent_key"] = key
        st.session_state["history"] = []
    return st.session_state["agent"]


def _memory_snapshot(conn, account_id: str, member_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT key, value, scope, member_id FROM memory_facts
           WHERE account_id=? AND (scope='shared' OR member_id=?)
           ORDER BY updated_at DESC""",
        (account_id, member_id),
    ).fetchall()
    return [dict(r) for r in rows]


def _bookings_snapshot(conn, member_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT booking_id, room_id, date, start, end, status
           FROM bookings WHERE member_id=? ORDER BY date DESC LIMIT 10""",
        (member_id,),
    ).fetchall()
    return [dict(r) for r in rows]


# ── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏢")
    st.title("ServiceMate")
    st.caption("Office Facilities Desk · V03")

    st.divider()
    st.subheader("Session settings")

    member_id = st.selectbox(
        "Who are you?",
        options=["MEM-1", "MEM-2"],
        format_func=lambda m: "Aarav (MEM-1)" if m == "MEM-1" else "Diya (MEM-2)",
        key="member_select",
    )

    session_date = st.date_input(
        "Session date",
        value=date(2026, 1, 12),
        min_value=date(2025, 1, 1),
        max_value=date(2030, 12, 31),
        key="session_date",
    ).strftime("%Y-%m-%d")

    backend = st.selectbox(
        "LLM backend",
        options=["mock", "gemini"],
        format_func=lambda b: "🤖 Gemini (Google AI)" if b == "gemini" else "⚙️ Mock (offline)",
        key="backend_select",
    )

    if backend == "gemini":
        api_key_input = st.text_input(
            "Gemini API key",
            value=os.environ.get("GEMINI_API_KEY", ""),
            type="password",
            placeholder="AIzaSy...",
            key="api_key_input",
            help="Get a free key at aistudio.google.com/app/apikey",
        )
        if api_key_input:
            os.environ["GEMINI_API_KEY"] = api_key_input
        gemini_model = st.selectbox(
            "Model",
            options=["gemini-1.5-flash", "gemini-1.5-flash-8b"],
            key="model_select",
        )
        os.environ["GEMINI_MODEL"] = gemini_model

    os.environ["SERVICEMATE_LLM"] = backend

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("New session", use_container_width=True, type="secondary"):
            for k in ("agent", "agent_key", "history"):
                st.session_state.pop(k, None)
            st.rerun()
    with col2:
        if st.button("Reset DB", use_container_width=True, type="secondary",
                     help="Wipe and reseed the database (clears all bookings/memory)"):
            from servicemate.db.database import get_conn, reset_db, seed
            conn = get_conn()
            reset_db(conn)
            seed(conn)
            st.cache_resource.clear()
            for k in ("agent", "agent_key", "history"):
                st.session_state.pop(k, None)
            st.success("DB reset.")
            st.rerun()

    st.divider()
    st.caption(
        "AIMLCZG521 · Group 110 · V03\n\n"
        "Shared account: Aarav (MEM-1) and Diya (MEM-2) share account ACC-100. "
        "Private preferences are never shown to the other member."
    )


# ── main chat area ────────────────────────────────────────────────────────────
agent = _get_or_create_agent(member_id, session_date, backend)
conn  = _get_db_conn()

member_name = _member_name(conn, member_id)
other_name  = "Diya" if member_id == "MEM-1" else "Aarav"

st.markdown(
    f"<div class='info-badge'>👤 <b>{member_name}</b> &nbsp;·&nbsp; "
    f"📅 {session_date} &nbsp;·&nbsp; "
    f"🤖 {agent.llm.name}</div>",
    unsafe_allow_html=True,
)

# split layout: chat on left, state panel on right
chat_col, state_col = st.columns([2, 1])

with chat_col:
    st.subheader("Chat")

    # render history
    history: list[dict] = st.session_state.get("history", [])
    chat_html = "<div class='chat-container'>"
    for msg in history:
        if msg["role"] == "user":
            chat_html += (
                f"<div class='msg-row'>"
                f"<div class='user-bubble'>{msg['text']}</div>"
                f"</div>"
            )
        else:
            chat_html += (
                f"<div class='msg-row'>"
                f"<div class='bot-bubble'>{msg['text']}</div>"
                f"</div>"
            )
    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)

    # welcome message if no history
    if not history:
        st.info(
            f"Hello {member_name}! I'm your office facilities assistant. "
            f"I can help you check room availability, book or cancel meeting rooms, "
            f"and raise maintenance tickets.\n\n"
            f"Try: *\"Is Kestrel free on 2026-01-20 from 10:00 to 11:00?\"*"
        )

    # input row
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Your message",
            placeholder="e.g. book Kestrel on 2026-01-20 from 10:00 to 11:00",
            label_visibility="collapsed",
        )
        col_send, col_suggest = st.columns([1, 3])
        with col_send:
            submitted = st.form_submit_button("Send ➤", use_container_width=True, type="primary")

    if submitted and user_input.strip():
        with st.spinner("Thinking..."):
            reply = agent.handle_turn(user_input.strip())
        st.session_state.setdefault("history", []).append(
            {"role": "user",  "text": user_input.strip()}
        )
        st.session_state["history"].append(
            {"role": "bot",   "text": reply}
        )
        st.rerun()

    # quick suggestion buttons
    st.caption("Quick suggestions:")
    suggestions = [
        "What rooms are available on 2026-01-20 from 10:00 to 11:00?",
        "Book Kestrel on 2026-01-20 from 10:00 to 11:00",
        "What are my bookings?",
        "What do you remember about me?",
        "Raise a ticket — projector broken in Kestrel",
    ]
    cols = st.columns(len(suggestions))
    for col, sug in zip(cols, suggestions):
        with col:
            if st.button(sug[:30] + ("…" if len(sug) > 30 else ""),
                         key=f"sug_{sug[:20]}", use_container_width=True,
                         help=sug):
                with st.spinner("Thinking..."):
                    reply = agent.handle_turn(sug)
                st.session_state.setdefault("history", []).append(
                    {"role": "user", "text": sug}
                )
                st.session_state["history"].append(
                    {"role": "bot",  "text": reply}
                )
                st.rerun()


with state_col:
    st.subheader("Memory & State")

    with st.expander("📋 My bookings", expanded=True):
        bookings = _bookings_snapshot(conn, member_id)
        if bookings:
            for b in bookings:
                status_icon = "✅" if b["status"] == "booked" else "❌"
                st.markdown(
                    f"{status_icon} **{b['room_id']}** · {b['date']}  \n"
                    f"{b['start']}–{b['end']}  \n"
                    f"<small>{b['booking_id']}</small>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No bookings yet.")

    with st.expander("🧠 Memory facts", expanded=True):
        facts = _memory_snapshot(conn, "ACC-100", member_id)
        if facts:
            for f in facts:
                scope_badge = "🔒 private" if f["scope"] == "private" else "🌐 shared"
                st.markdown(
                    f"**{f['key']}:** {f['value']}  \n"
                    f"<small>{scope_badge}</small>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No memory facts yet.")

    with st.expander("⚙️ Conversation state"):
        state = agent.state
        st.json({
            "session_id":  state.session_id,
            "turn":        state.turn,
            "member":      member_id,
            "date":        session_date,
            "pending":     str(state.pending) if state.pending else None,
            "slots":       state.slots,
            "stm_turns":   len(state.short_term.turns) if state.short_term else 0,
        })

    with st.expander(f"🔑 Privacy: {other_name} cannot see your private facts"):
        my_private = conn.execute(
            """SELECT key, value FROM memory_facts
               WHERE account_id='ACC-100' AND member_id=? AND scope='private'""",
            (member_id,),
        ).fetchall()
        if my_private:
            for row in my_private:
                st.markdown(f"🔒 **{row['key']}:** {row['value']}")
        else:
            st.caption("No private facts yet.")
