"""ServiceMate — Streamlit Chatbot Interface."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import date

# ── package path ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
SRC  = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GEMINI_MODEL",    "gemini-3.5-flash-lite")
os.environ.setdefault("SERVICEMATE_LLM", "mock")

import streamlit as st

st.set_page_config(
    page_title="ServiceMate",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem !important; padding-bottom: 1rem !important; }

/* ── app header ── */
.app-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 20px 28px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 16px;
}
.app-header-icon {
    font-size: 2.4rem;
    background: rgba(255,255,255,0.12);
    border-radius: 12px;
    width: 56px; height: 56px;
    display: flex; align-items: center; justify-content: center;
}
.app-header-title { color: white; font-size: 1.5rem; font-weight: 700; margin: 0; }
.app-header-sub { color: rgba(255,255,255,0.65); font-size: 0.82rem; margin: 2px 0 0 0; }
.session-badge {
    margin-left: auto;
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 6px 14px;
    color: rgba(255,255,255,0.9);
    font-size: 0.8rem;
    white-space: nowrap;
}

/* ── chat window ── */
.chat-window {
    background: #f8f9fb;
    border-radius: 16px;
    padding: 20px;
    min-height: 460px;
    max-height: 460px;
    overflow-y: auto;
    border: 1px solid #e8eaed;
    display: flex;
    flex-direction: column;
    gap: 12px;
    scroll-behavior: smooth;
}

/* ── welcome card ── */
.welcome-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 14px;
    padding: 20px;
    color: white;
    text-align: center;
    margin: auto 0;
}
.welcome-card h3 { margin: 0 0 8px 0; font-size: 1.1rem; }
.welcome-card p  { margin: 0; font-size: 0.85rem; opacity: 0.9; }

/* ── message rows ── */
.msg-user { display: flex; justify-content: flex-end; gap: 10px; align-items: flex-end; }
.msg-bot  { display: flex; justify-content: flex-start; gap: 10px; align-items: flex-end; }

.avatar {
    width: 34px; height: 34px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700; flex-shrink: 0;
}
.avatar-user { background: linear-gradient(135deg, #667eea, #764ba2); color: white; }
.avatar-bot  { background: linear-gradient(135deg, #11998e, #38ef7d); color: white; }

.bubble {
    max-width: 72%;
    padding: 11px 16px;
    border-radius: 18px;
    font-size: 0.9rem;
    line-height: 1.5;
    word-wrap: break-word;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
}
.bubble-user {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-bottom-right-radius: 4px;
}
.bubble-bot {
    background: white;
    color: #1e293b;
    border: 1px solid #e2e8f0;
    border-bottom-left-radius: 4px;
}

/* ── input area ── */
.input-area {
    background: white;
    border-radius: 16px;
    border: 2px solid #e2e8f0;
    padding: 4px 4px 4px 16px;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 12px;
    transition: border-color 0.2s;
}
.input-area:focus-within { border-color: #667eea; }

/* ── suggestion chips ── */
.chip-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
.chip {
    background: white;
    border: 1.5px solid #e2e8f0;
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 0.78rem;
    color: #475569;
    cursor: pointer;
    transition: all 0.15s;
    white-space: nowrap;
}
.chip:hover { border-color: #667eea; color: #667eea; background: #f0f0ff; }

/* ── state panel cards ── */
.panel-card {
    background: white;
    border-radius: 12px;
    border: 1px solid #e8eaed;
    padding: 14px 16px;
    margin-bottom: 12px;
}
.panel-card-title {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 10px;
}
.booking-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid #f1f5f9;
}
.booking-row:last-child { border-bottom: none; }
.booking-dot {
    width: 8px; height: 8px; border-radius: 50%;
    margin-top: 6px; flex-shrink: 0;
}
.dot-green { background: #22c55e; }
.dot-red   { background: #ef4444; }
.booking-info { font-size: 0.82rem; color: #334155; }
.booking-room { font-weight: 600; }
.booking-time { color: #64748b; font-size: 0.78rem; }
.booking-id   { color: #94a3b8; font-size: 0.72rem; font-family: monospace; }

.fact-row {
    display: flex; align-items: flex-start; gap: 8px;
    padding: 7px 0; border-bottom: 1px solid #f1f5f9;
}
.fact-row:last-child { border-bottom: none; }
.fact-key   { font-weight: 600; font-size: 0.82rem; color: #334155; }
.fact-value { font-size: 0.82rem; color: #64748b; }
.scope-tag  {
    font-size: 0.68rem; padding: 2px 7px; border-radius: 10px;
    font-weight: 600; white-space: nowrap;
}
.scope-private { background: #fef3c7; color: #d97706; }
.scope-shared  { background: #dcfce7; color: #16a34a; }

.empty-state { color: #94a3b8; font-size: 0.82rem; text-align: center; padding: 12px 0; }

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1a2744 100%) !important;
}
/* all text in sidebar */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div { color: #cbd5e1 !important; }
/* dividers */
[data-testid="stSidebar"] hr { border-color: #334155 !important; opacity: 1 !important; }
/* sidebar buttons */
[data-testid="stSidebar"] .stButton > button {
    background: #1e3a5f !important;
    color: #f1f5f9 !important;
    border: 1px solid #3b82f6 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #2563eb !important;
    border-color: #60a5fa !important;
    color: #ffffff !important;
}

/* override Streamlit form button */
button[kind="primaryFormSubmit"], button[kind="primary"] {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ── helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource
def _get_db_conn():
    from servicemate.db.database import get_conn, ensure_seeded
    ensure_seeded()
    return get_conn()


def _member_name(conn, member_id: str) -> str:
    row = conn.execute("SELECT name FROM members WHERE member_id=?", (member_id,)).fetchone()
    return row["name"] if row else member_id


def _get_or_create_agent(member_id: str, session_date: str, backend: str):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    model   = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    key = f"{member_id}|{session_date}|{backend}|{api_key}|{model}"
    if st.session_state.get("agent_key") != key:
        from servicemate.app import start_session
        try:
            agent = start_session(member_id=member_id, session_date=session_date,
                                  backend=backend, conn=_get_db_conn())
        except ValueError as exc:
            st.error(f"Cannot start agent: {exc}")
            st.stop()
        st.session_state.update({"agent": agent, "agent_key": key, "history": []})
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


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:

    # ── Logo & title ──────────────────────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding:20px 0 12px;'>
      <div style='font-size:3rem; line-height:1;'>🏢</div>
      <div style='font-size:1.2rem; font-weight:700; color:#f8fafc; margin-top:6px;
                  letter-spacing:-0.3px;'>ServiceMate</div>
      <div style='font-size:0.72rem; color:#64748b; margin-top:3px;'>
        Office Facilities Desk &nbsp;·&nbsp; V03</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Session ───────────────────────────────────────────────────────────────
    st.markdown("<p style='font-size:0.7rem;font-weight:700;letter-spacing:.1em;"
                "text-transform:uppercase;color:#64748b;margin-bottom:6px;'>Session</p>",
                unsafe_allow_html=True)

    member_id = st.selectbox(
        "Member", options=["MEM-1", "MEM-2"],
        format_func=lambda m: "👤 Aarav (MEM-1)" if m == "MEM-1" else "👤 Diya (MEM-2)",
        key="member_select",
    )
    session_date = st.date_input(
        "Session date", value=date(2026, 1, 12),
        min_value=date(2025, 1, 1), max_value=date(2030, 12, 31),
        key="session_date",
    ).strftime("%Y-%m-%d")

    st.divider()

    # ── Backend ───────────────────────────────────────────────────────────────
    st.markdown("<p style='font-size:0.7rem;font-weight:700;letter-spacing:.1em;"
                "text-transform:uppercase;color:#64748b;margin-bottom:6px;'>LLM Backend</p>",
                unsafe_allow_html=True)

    backend = st.radio(
        "Backend", options=["mock", "gemini", "groq"],
        format_func=lambda b: {"mock": "⚙️ Mock (offline)", "gemini": "✨ Gemini (Google AI)", "groq": "⚡ Groq (fast LPU)"}[b],
        key="backend_select",
        label_visibility="collapsed",
        horizontal=False,
    )
    os.environ["SERVICEMATE_LLM"] = backend

    # ── Gemini-only section ───────────────────────────────────────────────────
    if backend == "gemini":
        st.markdown("<p style='font-size:0.7rem;font-weight:700;letter-spacing:.1em;"
                    "text-transform:uppercase;color:#64748b;margin:14px 0 6px;'>Gemini API Key</p>",
                    unsafe_allow_html=True)

        api_key_input = st.text_input(
            "Paste your key",
            type="password",
            placeholder="Paste your Gemini API key…",
            key="gemini_api_key_input",
            help="Get a free key at aistudio.google.com/app/apikey",
        )

        applied_key = st.session_state.get("applied_gemini_key", "")

        if st.button("✅ Apply Key", use_container_width=True, key="apply_key_btn"):
            if api_key_input:
                clean_key = "".join(c for c in api_key_input if c.isprintable()).strip()
                os.environ["GEMINI_API_KEY"] = clean_key
                st.session_state["applied_gemini_key"] = clean_key
                st.session_state.pop("model_select", None)
                for k in ("agent", "agent_key"):
                    st.session_state.pop(k, None)
                applied_key = clean_key
                st.rerun()
            else:
                st.warning("Paste your API key above first.")

        if applied_key:
            st.success("Key applied — ready to chat")
        else:
            st.info("Enter key and click Apply")

        if applied_key:
            os.environ["GEMINI_API_KEY"] = applied_key

        st.markdown("<p style='font-size:0.7rem;font-weight:700;letter-spacing:.1em;"
                    "text-transform:uppercase;color:#64748b;margin:12px 0 6px;'>Model</p>",
                    unsafe_allow_html=True)
        _GEMINI_MODELS = [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
        ]
        if st.session_state.get("model_select") not in _GEMINI_MODELS:
            st.session_state.pop("model_select", None)
        gemini_model = st.selectbox(
            "Model",
            options=_GEMINI_MODELS,
            key="model_select",
            label_visibility="collapsed",
        )
        os.environ["GEMINI_MODEL"] = gemini_model

    # ── Groq-only section ─────────────────────────────────────────────────────
    elif backend == "groq":
        st.markdown("<p style='font-size:0.7rem;font-weight:700;letter-spacing:.1em;"
                    "text-transform:uppercase;color:#64748b;margin:14px 0 6px;'>Groq API Key</p>",
                    unsafe_allow_html=True)

        groq_key_input = st.text_input(
            "Paste your Groq key",
            type="password",
            placeholder="Paste your Groq API key…",
            key="groq_api_key_input",
            help="Get a free key at console.groq.com/keys",
        )

        applied_groq_key = st.session_state.get("applied_groq_key", "")

        if st.button("✅ Apply Key", use_container_width=True, key="apply_key_btn"):
            if groq_key_input:
                clean_key = "".join(c for c in groq_key_input if c.isprintable()).strip()
                os.environ["GROQ_API_KEY"] = clean_key
                st.session_state["applied_groq_key"] = clean_key
                st.session_state.pop("groq_model_select", None)
                for k in ("agent", "agent_key"):
                    st.session_state.pop(k, None)
                applied_groq_key = clean_key
                st.rerun()
            else:
                st.warning("Paste your API key above first.")

        if applied_groq_key:
            st.success("Key applied — ready to chat")
        else:
            st.info("Enter key and click Apply")

        if applied_groq_key:
            os.environ["GROQ_API_KEY"] = applied_groq_key

        st.markdown("<p style='font-size:0.7rem;font-weight:700;letter-spacing:.1em;"
                    "text-transform:uppercase;color:#64748b;margin:12px 0 6px;'>Model</p>",
                    unsafe_allow_html=True)
        _GROQ_MODELS = [
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "gemma2-9b-it",
        ]
        if st.session_state.get("groq_model_select") not in _GROQ_MODELS:
            st.session_state.pop("groq_model_select", None)
        groq_model = st.selectbox(
            "Model",
            options=_GROQ_MODELS,
            key="groq_model_select",
            label_visibility="collapsed",
        )
        os.environ["GROQ_MODEL"] = groq_model

    else:
        applied_key = st.session_state.get("applied_gemini_key", "")

    st.divider()

    # ── Action buttons ────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 New chat", use_container_width=True):
            for k in ("agent", "agent_key", "history"):
                st.session_state.pop(k, None)
            st.rerun()
    with c2:
        if st.button("🗑️ Reset DB", use_container_width=True):
            from servicemate.db.database import reset_db, seed
            reset_db(_get_db_conn()); seed(_get_db_conn())
            st.cache_resource.clear()
            for k in ("agent", "agent_key", "history"):
                st.session_state.pop(k, None)
            st.rerun()

    st.divider()

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style='font-size:0.7rem; color:#475569; line-height:1.7; text-align:center;'>
      Group 110 &nbsp;·&nbsp; AIMLCZG521<br>
      Aarav &amp; Diya share <b style='color:#94a3b8;'>ACC-100</b><br>
      Private facts hidden across members
    </div>
    """, unsafe_allow_html=True)


# ── main ──────────────────────────────────────────────────────────────────────
agent       = _get_or_create_agent(member_id, session_date, backend)
conn        = _get_db_conn()
member_name = _member_name(conn, member_id)
initials    = "".join(w[0] for w in member_name.split()[:2]).upper()
backend_label = (
    "Mock" if backend == "mock"
    else f"Groq · {os.environ.get('GROQ_MODEL', '')}" if backend == "groq"
    else f"Gemini · {os.environ.get('GEMINI_MODEL', '')}"
)

# ── header ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="app-header">
  <div class="app-header-icon">🏢</div>
  <div>
    <p class="app-header-title">ServiceMate</p>
    <p class="app-header-sub">Office Facilities Assistant &nbsp;·&nbsp; Shared Account V03</p>
  </div>
  <div class="session-badge">
    👤 {member_name} &nbsp;|&nbsp; 📅 {session_date} &nbsp;|&nbsp; ⚡ {backend_label}
  </div>
</div>
""", unsafe_allow_html=True)

# ── two-column layout ─────────────────────────────────────────────────────────
chat_col, panel_col = st.columns([3, 1], gap="large")

with chat_col:
    history: list[dict] = st.session_state.get("history", [])

    # chat window
    if not history:
        st.markdown(f"""
        <div class="chat-window" style="justify-content:center; align-items:center;">
          <div class="welcome-card">
            <h3>👋 Hello, {member_name}!</h3>
            <p>I'm your office facilities assistant.<br>
               Check room availability, book or cancel rooms,<br>
               raise maintenance tickets, and more.</p>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        msgs_html = ""
        for msg in history:
            if msg["role"] == "user":
                msgs_html += f"""
                <div class="msg-user">
                  <div class="bubble bubble-user">{msg['text']}</div>
                  <div class="avatar avatar-user">{initials}</div>
                </div>"""
            else:
                bot_text = msg['text'].replace('\n', '<br>')
                msgs_html += f"""
                <div class="msg-bot">
                  <div class="avatar avatar-bot">SM</div>
                  <div class="bubble bubble-bot">{bot_text}</div>
                </div>"""
        # typing indicator shown inside chat window while agent is running
        if st.session_state.get("_pending_input"):
            msgs_html += """
                <div class="msg-bot">
                  <div class="avatar avatar-bot">SM</div>
                  <div class="bubble bubble-bot" style="color:#94a3b8;font-style:italic;">
                    Thinking&nbsp;<span style="letter-spacing:2px;">···</span>
                  </div>
                </div>"""
        st.markdown(f'<div class="chat-window">{msgs_html}</div>', unsafe_allow_html=True)

    # input form
    with st.form("chat_form", clear_on_submit=True):
        cols = st.columns([10, 1])
        with cols[0]:
            user_input = st.text_input(
                "msg", placeholder="Type a message…  (e.g. Is Kestrel free tomorrow 2–3pm?)",
                label_visibility="collapsed", key="msg_input",
            )
        with cols[1]:
            submitted = st.form_submit_button("➤", use_container_width=True, type="primary")

    if submitted and user_input.strip():
        # Guard: key-based backends require a key to be applied first
        if backend == "gemini" and not st.session_state.get("applied_gemini_key"):
            st.error("⚠️ Enter your Gemini API key in the sidebar and click **Apply Key** before chatting.")
        elif backend == "groq" and not st.session_state.get("applied_groq_key"):
            st.error("⚠️ Enter your Groq API key in the sidebar and click **Apply Key** before chatting.")
        else:
            # 1. Show user message immediately
            st.session_state.setdefault("history", []).append(
                {"role": "user", "text": user_input.strip()}
            )
            st.session_state["_pending_input"] = user_input.strip()
            st.rerun()

    # process pending agent call (runs on the rerun AFTER user message is shown)
    if st.session_state.get("_pending_input"):
        pending_text = st.session_state.pop("_pending_input")
        reply = agent.handle_turn(pending_text)
        st.session_state.setdefault("history", []).append(
            {"role": "bot", "text": reply}
        )
        st.rerun()

    # suggestion chips
    suggestions = [
        ("🔍 Check rooms", "Is any room free on 2026-01-20 from 10:00 to 11:00?"),
        ("📅 Book Kestrel", "Book Kestrel on 2026-01-20 from 10:00 to 11:00"),
        ("📋 My bookings", "What are my bookings?"),
        ("🧠 Memory", "What do you remember about me?"),
        ("🔧 Raise ticket", "The projector in Kestrel is broken"),
    ]
    chip_cols = st.columns(len(suggestions))
    for col, (label, text) in zip(chip_cols, suggestions):
        with col:
            if st.button(label, key=f"chip_{label}", use_container_width=True):
                if backend == "gemini" and not st.session_state.get("applied_gemini_key"):
                    st.error("⚠️ Apply your Gemini API key in the sidebar first.")
                elif backend == "groq" and not st.session_state.get("applied_groq_key"):
                    st.error("⚠️ Apply your Groq API key in the sidebar first.")
                else:
                    st.session_state.setdefault("history", []).append(
                        {"role": "user", "text": text}
                    )
                    st.session_state["_pending_input"] = text
                    st.rerun()


# ── right panel ───────────────────────────────────────────────────────────────
with panel_col:
    # bookings card
    bookings = _bookings_snapshot(conn, member_id)
    rows_html = ""
    if bookings:
        for b in bookings:
            dot  = "dot-green" if b["status"] == "booked" else "dot-red"
            rows_html += f"""
            <div class="booking-row">
              <div class="booking-dot {dot}"></div>
              <div class="booking-info">
                <div class="booking-room">{b['room_id']}</div>
                <div class="booking-time">{b['date']} · {b['start']}–{b['end']}</div>
                <div class="booking-id">{b['booking_id']}</div>
              </div>
            </div>"""
    else:
        rows_html = '<div class="empty-state">No bookings yet</div>'

    st.markdown(f"""
    <div class="panel-card">
      <div class="panel-card-title">📋 My Bookings</div>
      {rows_html}
    </div>
    """, unsafe_allow_html=True)

    # memory facts card
    facts = _memory_snapshot(conn, "ACC-100", member_id)
    facts_html = ""
    if facts:
        for f in facts:
            tag_cls = "scope-private" if f["scope"] == "private" else "scope-shared"
            tag_lbl = "🔒 private" if f["scope"] == "private" else "🌐 shared"
            facts_html += f"""
            <div class="fact-row">
              <div>
                <div class="fact-key">{f['key']}</div>
                <div class="fact-value">{f['value']}</div>
              </div>
              <span class="scope-tag {tag_cls}" style="margin-left:auto;">{tag_lbl}</span>
            </div>"""
    else:
        facts_html = '<div class="empty-state">No memory facts yet</div>'

    st.markdown(f"""
    <div class="panel-card">
      <div class="panel-card-title">🧠 Memory Facts</div>
      {facts_html}
    </div>
    """, unsafe_allow_html=True)

    # conversation state card
    state = agent.state
    with st.expander("⚙️ Debug state", expanded=False):
        st.json({
            "turn":    state.turn,
            "pending": str(state.pending) if state.pending else None,
            "slots":   state.slots,
        })

    # ── Task 5: Model analytics card ──────────────────────────────────────────
    import json as _json
    from pathlib import Path as _Path
    from collections import defaultdict as _dd

    _log = _Path("logs/run.log")
    if _log.exists():
        _per = _dd(lambda: {"calls": 0, "ptok": 0, "ctok": 0, "lat": 0.0})
        for _ln in _log.read_text().splitlines():
            try:
                _r = _json.loads(_ln)
            except Exception:
                continue
            if _r.get("kind") != "llm_call":
                continue
            _m = _per[_r["model"]]
            _m["calls"] += 1
            _m["ptok"] += _r.get("prompt_tokens", 0)
            _m["ctok"] += _r.get("completion_tokens", 0)
            _m["lat"]  += _r.get("latency_ms", 0.0)

        if _per:
            rows_m = ""
            for _mod, _d in sorted(_per.items()):
                _avg_ms  = _d["lat"] / _d["calls"] if _d["calls"] else 0
                _tot_tok = _d["ptok"] + _d["ctok"]
                rows_m += f"""
                <div style='display:flex;justify-content:space-between;padding:6px 0;
                            border-bottom:1px solid #1e293b;font-size:0.78rem;'>
                  <div style='color:#94a3b8;max-width:120px;word-break:break-all;'>{_mod}</div>
                  <div style='text-align:right;'>
                    <span style='color:#f1f5f9;'>{_d['calls']} calls</span><br>
                    <span style='color:#38bdf8;'>{_tot_tok:,} tok</span><br>
                    <span style='color:#a78bfa;'>{_avg_ms:.0f} ms</span>
                  </div>
                </div>"""
            st.markdown(f"""
            <div class="panel-card">
              <div class="panel-card-title">📊 Task 5 — Model Stats</div>
              <div style='font-size:0.68rem;color:#64748b;margin-bottom:8px;'>from logs/run.log</div>
              {rows_m}
              <div style='font-size:0.7rem;color:#475569;margin-top:8px;line-height:1.6;'>
                tok = prompt + completion &nbsp;·&nbsp; ms = avg latency/call
              </div>
            </div>
            """, unsafe_allow_html=True)
