"""Session factory + interactive CLI.

Each session is a fresh process-level object bound to one account, one member,
and one session date. Later sessions re-open the same SQLite DB, so long-term
memory persists across restarts (Task 4c / rubric).

Usage:
  python -m servicemate --member MEM-1 --date 2026-01-12
  python -m servicemate --member MEM-2 --date 2026-01-20 --backend gemini
  python -m servicemate --reset           # reseed the synthetic DB
"""
from __future__ import annotations

import argparse
import uuid

from .agent import Agent
from .conversation import ConversationState
from .db.database import ensure_seeded, get_conn, reset_db, seed
from .llm import get_llm
from .logging_util import RunLogger


def start_session(*, account_id: str = "ACC-100", member_id: str = "MEM-1",
                  session_date: str = "2026-01-12", backend: str | None = None,
                  prompt_version: str = "v2", session_id: str | None = None,
                  conn=None, logger: RunLogger | None = None) -> Agent:
    if conn is None:
        ensure_seeded()
        conn = get_conn()
    state = ConversationState(
        session_id=session_id or ("S-" + uuid.uuid4().hex[:6]),
        account_id=account_id, member_id=member_id, session_date=session_date,
    )
    return Agent(state, conn, llm=get_llm(backend), logger=logger, prompt_version=prompt_version)


def _member_name(conn, member_id: str) -> str:
    row = conn.execute("SELECT name FROM members WHERE member_id=?", (member_id,)).fetchone()
    return row["name"] if row else member_id


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="servicemate", description="ServiceMate — office facilities desk assistant")
    p.add_argument("--account", default="ACC-100")
    p.add_argument("--member", default="MEM-1", help="member id, e.g. MEM-1 (Aarav) or MEM-2 (Diya)")
    p.add_argument("--date", default="2026-01-12", help="session date YYYY-MM-DD")
    p.add_argument("--backend", default=None, help="gemini | mock (default from .env)")
    p.add_argument("--prompt", default="v2", help="system prompt version: v1 | v2")
    p.add_argument("--reset", action="store_true", help="reset and reseed the DB, then exit")
    p.add_argument("--web", action="store_true", help="launch the browser chat UI instead of the CLI")
    p.add_argument("--port", type=int, default=8000, help="port for --web (default 8000)")
    args = p.parse_args(argv)

    if args.web:
        from .web import serve
        serve(port=args.port)
        return 0

    if args.reset:
        conn = get_conn()
        reset_db(conn)
        seed(conn)
        print("Database reset and reseeded.")
        return 0

    agent = start_session(account_id=args.account, member_id=args.member,
                          session_date=args.date, backend=args.backend, prompt_version=args.prompt)
    name = _member_name(agent.conn, args.member)
    print(f"ServiceMate — session {agent.state.session_id} | {name} ({args.member}) | date {args.date} | LLM {agent.llm.name}")
    print("Type your message. Ctrl-C or 'quit' to exit.\n")
    try:
        while True:
            try:
                user = input("you> ").strip()
            except EOFError:
                break
            if not user:
                continue
            if user.lower() in {"quit", "exit"}:
                break
            reply = agent.handle_turn(user)
            print(f"bot> {reply}\n")
    except KeyboardInterrupt:
        print()
    print("Session ended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
