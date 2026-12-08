"""Minimal browser chat UI for ServiceMate — standard library only.

Serves a single-page chat at http://localhost:8000. Lets you switch the
speaking member (Aarav / Diya) and the session date, so the V03 shared-account
behaviour (private vs shared memory, ownership) is visible in a browser.

No web framework: http.server + a little HTML/JS. Run:
    python -m servicemate --web                 # mock backend (default)
    SERVICEMATE_LLM=ollama python -m servicemate --web
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .app import start_session
from .db.database import ensure_seeded, get_conn, reset_db, seed

# One shared DB connection + a cache of agents keyed by (member, date).
_CONN = None
_AGENTS: dict[tuple[str, str], object] = {}


def _conn():
    global _CONN
    if _CONN is None:
        ensure_seeded()
        _CONN = get_conn()
    return _CONN


def _agent(member: str, date: str):
    key = (member, date)
    if key not in _AGENTS:
        _AGENTS[key] = start_session(member_id=member, session_date=date,
                                     session_id=f"WEB-{member}-{date}", conn=_conn())
    return _AGENTS[key]


def _member_name(member: str) -> str:
    row = _conn().execute("SELECT name FROM members WHERE member_id=?", (member,)).fetchone()
    return row["name"] if row else member


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ServiceMate — Facilities Desk</title>
<style>
  :root{--bg:#0f172a;--panel:#1e293b;--me:#2563eb;--bot:#334155;--txt:#e2e8f0;--mut:#94a3b8;--line:#334155}
  *{box-sizing:border-box} body{margin:0;font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--txt);height:100vh;display:flex;flex-direction:column}
  header{padding:12px 16px;background:var(--panel);border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center;flex-wrap:wrap}
  header h1{font-size:16px;margin:0 12px 0 0}
  header .who{color:var(--mut);font-size:13px}
  select,button,input{font:inherit;color:var(--txt);background:#0b1220;border:1px solid var(--line);border-radius:8px;padding:8px 10px}
  button{cursor:pointer} button.primary{background:var(--me);border-color:var(--me)}
  #log{flex:1;overflow:auto;padding:18px;display:flex;flex-direction:column;gap:10px;max-width:860px;width:100%;margin:0 auto}
  .msg{padding:10px 13px;border-radius:14px;max-width:78%;white-space:pre-wrap;word-wrap:break-word}
  .me{align-self:flex-end;background:var(--me);border-bottom-right-radius:4px}
  .bot{align-self:flex-start;background:var(--bot);border-bottom-left-radius:4px}
  .sys{align-self:center;color:var(--mut);font-size:12px}
  form{display:flex;gap:8px;padding:12px 18px;background:var(--panel);border-top:1px solid var(--line);max-width:860px;width:100%;margin:0 auto}
  #text{flex:1}
  .chips{display:flex;gap:6px;flex-wrap:wrap;padding:8px 18px 0;max-width:860px;width:100%;margin:0 auto}
  .chip{font-size:12px;color:var(--mut);background:#0b1220;border:1px solid var(--line);border-radius:999px;padding:5px 10px;cursor:pointer}
</style></head>
<body>
<header>
  <h1>ServiceMate</h1>
  <span class="who">Office facilities desk · V03</span>
  <label>Who: <select id="member">
    <option value="MEM-1">Aarav (MEM-1)</option>
    <option value="MEM-2">Diya (MEM-2)</option>
  </select></label>
  <label>Date: <input id="date" value="2026-01-12" size="10"></label>
  <button id="reset">Reset DB</button>
</header>
<div class="chips">
  <span class="chip">is any room free tomorrow 2pm to 3pm for 4 people?</span>
  <span class="chip">book me one</span>
  <span class="chip">what are my bookings?</span>
  <span class="chip">I prefer ground-floor rooms</span>
  <span class="chip">what do you remember about me?</span>
  <span class="chip">the projector in Kestrel is broken</span>
</div>
<div id="log"></div>
<form id="f"><input id="text" placeholder="Type a message…" autocomplete="off" autofocus><button class="primary">Send</button></form>
<script>
const log=document.getElementById('log'),text=document.getElementById('text');
function add(role,content){const d=document.createElement('div');d.className='msg '+role;d.textContent=content;log.appendChild(d);log.scrollTop=log.scrollHeight;}
function sys(t){const d=document.createElement('div');d.className='msg sys';d.textContent=t;log.appendChild(d);}
sys('Session started. Switch "Who" to see shared-account privacy in action.');
async function send(msg){
  add('me',msg);
  const body={member:document.getElementById('member').value,date:document.getElementById('date').value,message:msg};
  try{const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const j=await r.json();add('bot',j.reply);}catch(e){add('bot','[error contacting server]');}
}
document.getElementById('f').addEventListener('submit',e=>{e.preventDefault();const m=text.value.trim();if(!m)return;text.value='';send(m);});
document.querySelectorAll('.chip').forEach(c=>c.addEventListener('click',()=>{text.value=c.textContent;text.focus();}));
document.getElementById('member').addEventListener('change',e=>sys('Now speaking as '+e.target.selectedOptions[0].text));
document.getElementById('reset').addEventListener('click',async()=>{await fetch('/api/reset',{method:'POST'});sys('Database reset and reseeded.');});
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        if self.path == "/api/reset":
            global _AGENTS
            reset_db(_conn()); seed(_conn()); _AGENTS = {}
            self._send(200, b'{"ok":true}', "application/json")
            return
        if self.path == "/api/chat":
            try:
                data = json.loads(raw)
                member = data.get("member", "MEM-1")
                date = data.get("date", "2026-01-12")
                message = (data.get("message") or "").strip()
                reply = _agent(member, date).handle_turn(message) if message else ""
                out = json.dumps({"reply": reply, "who": _member_name(member)}).encode()
                self._send(200, out, "application/json")
            except Exception as e:
                self._send(500, json.dumps({"reply": f"[server error: {e}]"}).encode(), "application/json")
            return
        self._send(404, b"not found", "text/plain")

    def log_message(self, *args):  # quieter console
        pass


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    ensure_seeded()
    httpd = HTTPServer((host, port), Handler)
    print(f"ServiceMate web UI → http://{host}:{port}  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    serve()
