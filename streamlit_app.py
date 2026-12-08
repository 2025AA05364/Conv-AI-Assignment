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

os.environ.setdefault("GEMINI_MODEL",    "gemini-2.0-flash")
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
    background: #0f172a !important;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] hr { border-color: #1e293b !important; }

/* ── all input / textarea ── */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
    background: #1e293b !important;
    background-color: #1e293b !important;
    color: #f1f5f9 !important;
    border: 1px solid #334155 !important;
    border-radius: 6px !important;
}
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] textarea::placeholder { color: #64748b !important; }

/* selectbox: uniform background across ALL children, remove internal separators ── */
[data-testid="stSidebar"] [data-baseweb="select"],
[data-testid="stSidebar"] [data-baseweb="select"] *:not(svg):not(path):not(polyline) {
    background:       #1e293b !important;
    background-color: #1e293b !important;
    border-color:     #334155 !important;
    box-shadow: none !important;
}
/* strip the internal left-border that separates text from arrow */
[data-testid="stSidebar"] [data-baseweb="select"] > div > div + div,
[data-testid="stSidebar"] [data-baseweb="select"] > div > div:last-child {
    border-left: none !important;
    border: none !important;
}
/* arrow indicator button — force dark bg regardless of inline styles */
[data-testid="stSidebar"] [data-baseweb="select"] [role="button"],
[data-testid="stSidebar"] [data-baseweb="select"] > div > div:last-child,
[data-testid="stSidebar"] [data-baseweb="select"] > div > div:last-child > div {
    background:       #1e293b !important;
    background-color: #1e293b !important;
}
/* arrow SVG — white on dark background */
[data-testid="stSidebar"] [data-baseweb="select"] svg,
[data-testid="stSidebar"] [data-baseweb="select"] svg * {
    fill: #ffffff !important;
    stroke: #ffffff !important;
    background: transparent !important;
    background-color: transparent !important;
}

/* ── date picker (base-input) ── */
[data-testid="stSidebar"] [data-baseweb="base-input"],
[data-testid="stSidebar"] [data-baseweb="base-input"] > div,
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-testid="stDateInput"] div {
    background:       #1e293b !important;
    background-color: #1e293b !important;
    border-color:     #334155 !important;
}
[data-testid="stSidebar"] [data-baseweb="base-input"] svg,
[data-testid="stSidebar"] [data-baseweb="input"] svg {
    fill: #cbd5e1 !important;
    stroke: #cbd5e1 !important;
    background: transparent !important;
    background-color: transparent !important;
}

/* ── sidebar buttons ── */
[data-testid="stSidebar"] .stButton button {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] .stButton button:hover {
    background: #334155 !important;
    border-color: #667eea !important;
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
    model   = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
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
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px 0;'>
      <div style='font-size:2.5rem;'>🏢</div>
      <div style='font-size:1.15rem; font-weight:700; color:#f8fafc; margin-top:4px;'>ServiceMate</div>
      <div style='font-size:0.75rem; color:#64748b; margin-top:2px;'>Office Facilities Desk · V03</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("<div style='font-size:0.72rem; font-weight:600; letter-spacing:0.08em; color:#64748b; text-transform:uppercase; margin-bottom:8px;'>Session</div>", unsafe_allow_html=True)

    member_id = st.selectbox(
        "Member",
        options=["MEM-1", "MEM-2"],
        format_func=lambda m: "👤 Aarav  (MEM-1)" if m == "MEM-1" else "👤 Diya   (MEM-2)",
        key="member_select",
        label_visibility="collapsed",
    )

    session_date = st.date_input(
        "Date", value=date(2026, 1, 12),
        min_value=date(2025, 1, 1), max_value=date(2030, 12, 31),
        key="session_date",
        label_visibility="collapsed",
    ).strftime("%Y-%m-%d")

    st.divider()
    st.markdown("<div style='font-size:0.72rem; font-weight:600; letter-spacing:0.08em; color:#64748b; text-transform:uppercase; margin-bottom:8px;'>LLM Backend</div>", unsafe_allow_html=True)

    backend = st.selectbox(
        "Backend",
        options=["mock", "gemini"],
        format_func=lambda b: "⚙️  Mock  (offline, deterministic)" if b == "mock" else "✨  Gemini  (Google AI)",
        key="backend_select",
        label_visibility="collapsed",
    )

    # ── Gemini API key ────────────────────────────────────────────────────────
    st.markdown("<div style='font-size:0.72rem; font-weight:600; letter-spacing:0.08em; color:#64748b; text-transform:uppercase; margin:12px 0 8px 0;'>Gemini API Key</div>", unsafe_allow_html=True)

    api_key_input = st.text_input(
        "Gemini API key",
        type="password",
        placeholder="AIzaSy...",
        key="gemini_api_key_input",
        label_visibility="collapsed",
        help="Get a free key at aistudio.google.com/app/apikey",
    )

    applied_key = st.session_state.get("applied_gemini_key", "")

    if st.button("Apply Key", use_container_width=True, key="apply_key_btn"):
        if api_key_input:
            clean_key = "".join(c for c in api_key_input if c.isprintable()).strip()
            os.environ["GEMINI_API_KEY"] = clean_key
            st.session_state["applied_gemini_key"] = clean_key
            # reset stale model selection and force agent recreation
            st.session_state.pop("model_select", None)
            for k in ("agent", "agent_key"):
                st.session_state.pop(k, None)
            applied_key = clean_key
            st.rerun()
        else:
            st.warning("Paste your API key first.")

    # status badge
    if applied_key:
        st.markdown("<div style='font-size:0.75rem; color:#22c55e; margin-top:4px;'>✓ Key applied — Gemini ready</div>", unsafe_allow_html=True)
    elif backend == "gemini":
        st.markdown("<div style='font-size:0.75rem; color:#ef4444; margin-top:4px;'>⚠ Enter key and click Apply to use Gemini</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div style='font-size:0.75rem; color:#64748b; margin-top:4px;'>Optional — needed only for Gemini backend</div>", unsafe_allow_html=True)

    # keep env in sync with applied key across reruns
    if applied_key:
        os.environ["GEMINI_API_KEY"] = applied_key

    if backend == "gemini":
        gemini_model = st.selectbox(
            "Model",
            options=[
                "gemini-2.0-flash",
                "gemini-2.0-flash-exp",
                "gemini-2.0-flash-lite",
                "gemini-1.5-flash",
                "gemini-1.5-flash-latest",
                "gemini-1.5-flash-8b",
                "gemini-1.5-pro",
                "gemini-1.5-pro-latest",
            ],
            key="model_select",
            label_visibility="collapsed",
        )
        os.environ["GEMINI_MODEL"] = gemini_model

    os.environ["SERVICEMATE_LLM"] = backend

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 New chat", use_container_width=True):
            for k in ("agent", "agent_key", "history"):
                st.session_state.pop(k, None)
            st.rerun()
    with c2:
        if st.button("🗑️ Reset DB", use_container_width=True,
                     help="Wipe and reseed all data"):
            from servicemate.db.database import get_conn, reset_db, seed
            reset_db(_get_db_conn()); seed(_get_db_conn())
            st.cache_resource.clear()
            for k in ("agent", "agent_key", "history"):
                st.session_state.pop(k, None)
            st.rerun()

    st.divider()
    st.markdown("""
    <div style='font-size:0.72rem; color:#475569; line-height:1.6;'>
      <b style='color:#94a3b8;'>Group 110 · V03</b><br>
      AIMLCZG521 · Group Assignment 1<br><br>
      Aarav &amp; Diya share <b>ACC-100</b>.<br>
      Private facts are never visible across members.
    </div>
    """, unsafe_allow_html=True)


# ── main ──────────────────────────────────────────────────────────────────────
agent       = _get_or_create_agent(member_id, session_date, backend)
conn        = _get_db_conn()
member_name = _member_name(conn, member_id)
initials    = "".join(w[0] for w in member_name.split()[:2]).upper()
backend_label = "Mock" if backend == "mock" else f"Gemini · {os.environ.get('GEMINI_MODEL','')}"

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
        # Guard: Gemini selected but no valid key applied yet
        if backend == "gemini" and not st.session_state.get("applied_gemini_key"):
            st.error("⚠️ Enter your Gemini API key in the sidebar and click **Apply Key** before chatting.")
        else:
            with st.spinner("Thinking…"):
                reply = agent.handle_turn(user_input.strip())
            st.session_state.setdefault("history", []).extend([
                {"role": "user", "text": user_input.strip()},
                {"role": "bot",  "text": reply},
            ])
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
                else:
                    with st.spinner("Thinking…"):
                        reply = agent.handle_turn(text)
                    st.session_state.setdefault("history", []).extend([
                        {"role": "user", "text": text},
                        {"role": "bot",  "text": reply},
                    ])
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
