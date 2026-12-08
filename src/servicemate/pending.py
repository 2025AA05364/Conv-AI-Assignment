"""Persist an in-flight confirmation across a program restart (Task 3d).

When a write needs confirmation the assistant stops and waits for the user. If
the program is interrupted at that moment, the pending action is saved here so a
later session for the same member resumes exactly where it left off — the user
can still answer "yes" after a restart and the booking/ticket completes. Only
one in-flight confirmation per member (account_id, member_id) is kept.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime

from .conversation import PendingAction


def save(conn, account_id: str, member_id: str, p: PendingAction) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO pending_actions
           (account_id, member_id, kind, description, tool, args_json, payload_json, created_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (account_id, member_id, p.kind, p.description, p.tool,
         json.dumps(p.args), json.dumps(p.payload),
         datetime.now(UTC).isoformat(timespec="seconds")),
    )
    conn.commit()


def load(conn, account_id: str, member_id: str) -> PendingAction | None:
    row = conn.execute(
        "SELECT * FROM pending_actions WHERE account_id=? AND member_id=?",
        (account_id, member_id),
    ).fetchone()
    if not row:
        return None
    return PendingAction(
        kind=row["kind"], description=row["description"], tool=row["tool"],
        args=json.loads(row["args_json"]), payload=json.loads(row["payload_json"]),
    )


def clear(conn, account_id: str, member_id: str) -> None:
    conn.execute(
        "DELETE FROM pending_actions WHERE account_id=? AND member_id=?",
        (account_id, member_id),
    )
    conn.commit()
