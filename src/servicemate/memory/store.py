"""Long-term + episodic memory with the V03 shared-account split.

A fact is either:
  * SHARED  (member_id NULL): visible to everyone on the account — e.g. office,
    floor, booking plan.
  * PRIVATE (member_id set): visible only to that member — e.g. "prefers
    ground-floor rooms", personal booking history.

Key behaviours required by Task 4:
  * save a fact (with explicit consent handled by the agent — Task 4d privacy),
  * retrieve + rank facts relevant to the current member and query,
  * UPDATE a changed fact so the old value is replaced (4c),
  * FORGET a fact so it is removed everywhere it was stored (4c),
  * recall truthfully for "what do you remember about me?" without leaking the
    other member's private facts (4d).

Persistence is SQLite, so memory survives a program restart (rubric: "memory
still works after restarting"). Each later session is a fresh process that
re-opens the same DB.
"""
from __future__ import annotations

from datetime import UTC, datetime
from string import punctuation

from ..db.database import get_conn


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, conn, account_id: str, member_id: str):
        self.conn = conn
        self.account_id = account_id
        self.member_id = member_id

    # -- write --------------------------------------------------------------
    def save_fact(self, key: str, value: str, *, scope: str, source: str = "user") -> dict:
        """Insert or update a fact. 'shared' facts are keyed per account;
        'private' facts per (account, member). Re-saving the same key UPDATES
        in place so a changed fact replaces the old one (Task 4c)."""
        assert scope in ("shared", "private")
        mid = None if scope == "shared" else self.member_id
        existing = self.conn.execute(
            """SELECT id FROM memory_facts
               WHERE account_id=? AND scope=? AND key=?
                 AND (member_id IS ? OR member_id = ?)""",
            (self.account_id, scope, key, mid, mid),
        ).fetchone()
        if existing:
            self.conn.execute(
                "UPDATE memory_facts SET value=?, updated_at=?, source=? WHERE id=?",
                (value, _now(), source, existing["id"]),
            )
            action = "updated"
        else:
            self.conn.execute(
                """INSERT INTO memory_facts (account_id, member_id, scope, key, value, updated_at, source)
                   VALUES (?,?,?,?,?,?,?)""",
                (self.account_id, mid, scope, key, value, _now(), source),
            )
            action = "created"
        self.conn.commit()
        return {"action": action, "key": key, "scope": scope}

    def forget(self, key: str, *, scope: str | None = None) -> int:
        """Remove visible facts by key, optionally restricted to one scope."""
        cur = self.conn.execute(
            """DELETE FROM memory_facts
               WHERE account_id=? AND key=?
                 AND (? IS NULL OR scope = ?)
                 AND (member_id = ? OR member_id IS NULL)""",
            (self.account_id, key, scope, scope, self.member_id),
        )
        self.conn.commit()
        return cur.rowcount

    def forget_fact(self, fact_id: int) -> bool:
        """Delete one visible fact without crossing the member privacy boundary.

        Private facts can only be deleted by their owner. Shared facts can be
        deleted by an account member because they are account-wide information.
        """
        cur = self.conn.execute(
            """DELETE FROM memory_facts
               WHERE id=? AND account_id=?
                 AND (member_id=? OR (scope='shared' AND member_id IS NULL))""",
            (int(fact_id), self.account_id, self.member_id),
        )
        self.conn.commit()
        return cur.rowcount == 1

    def record_event(self, kind: str, summary: str, date: str) -> None:
        self.conn.execute(
            "INSERT INTO memory_events (account_id, member_id, date, kind, summary) VALUES (?,?,?,?,?)",
            (self.account_id, self.member_id, date, kind, summary),
        )
        self.conn.commit()

    # -- read ---------------------------------------------------------------
    def visible_facts(self) -> list[dict]:
        """Facts this member may see: their private facts + account shared
        facts. The other member's private facts are never included (4d)."""
        rows = self.conn.execute(
            """SELECT scope, key, value, updated_at FROM memory_facts
               WHERE account_id=? AND (scope='shared' OR member_id=?)
               ORDER BY scope, key""",
            (self.account_id, self.member_id),
        ).fetchall()
        return [dict(r) for r in rows]

    def retrieve(self, query: str, limit: int = 5) -> list[dict]:
        """Rank visible facts by simple keyword overlap + recency. Kept
        intentionally simple and explainable; Task 4c tests an alternative
        (recency-only) against this."""
        facts = self.visible_facts()
        words = (word.strip(punctuation).lower() for word in query.split())
        q_terms = {word for word in words if len(word) > 2}
        scored = []
        for f in facts:
            text = f"{f['key']} {f['value']}".lower()
            overlap = sum(1 for t in q_terms if t in text)
            recency = f["updated_at"]
            scored.append((overlap, recency, f))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        matches = [fact for overlap, _, fact in scored if overlap > 0]
        return (matches or [fact for _, _, fact in scored])[:limit]

    def recent_events(self, limit: int = 5) -> list[dict]:
        rows = self.conn.execute(
            """SELECT date, kind, summary FROM memory_events
               WHERE account_id=? AND member_id=? ORDER BY id DESC LIMIT ?""",
            (self.account_id, self.member_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def recall_text(self) -> str:
        """Truthful answer to 'what do you remember about me?' (4d)."""
        facts = self.visible_facts()
        events = self.recent_events()
        if not facts and not events:
            return "I don't have anything saved about you yet."
        lines = []
        shared = [f for f in facts if f["scope"] == "shared"]
        private = [f for f in facts if f["scope"] == "private"]
        if private:
            lines.append("About you: " + "; ".join(f"{f['key']}={f['value']}" for f in private))
        if shared:
            lines.append("Shared on this account: " + "; ".join(f"{f['key']}={f['value']}" for f in shared))
        if events:
            lines.append("Recent activity: " + "; ".join(f"{e['date']} {e['summary']}" for e in events))
        return "\n".join(lines)


def open_store(account_id: str, member_id: str, conn=None) -> MemoryStore:
    return MemoryStore(conn or get_conn(), account_id, member_id)
