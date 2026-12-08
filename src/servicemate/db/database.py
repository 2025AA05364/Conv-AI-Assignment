"""SQLite data layer: schema, connection helper, and synthetic seed data.

All data is made up (Section 4: "Use only made-up (synthetic) customer data").

The schema encodes the V03 "shared family/team account" split:
  * `accounts`      — SHARED facts (office, floor, plan) for everyone on the account.
  * `members`       — the individual people who share one account.
  * `memory_facts`  — scope column is 'shared' (member_id NULL) or 'private'
                      (member_id set), so one person's private facts are never
                      returned to the other.
Bookings and tickets carry both account_id and member_id so ownership can be
checked (a member may only cancel/see their own records).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from ..config import CONFIG

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    label      TEXT NOT NULL,
    office     TEXT,              -- shared fact
    floor      TEXT,              -- shared fact
    plan       TEXT               -- shared fact (e.g. booking tier)
);

CREATE TABLE IF NOT EXISTS members (
    member_id  TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    name       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rooms (
    room_id   TEXT PRIMARY KEY,
    name      TEXT NOT NULL,
    floor     TEXT NOT NULL,
    capacity  INTEGER NOT NULL,
    has_vc    INTEGER NOT NULL DEFAULT 0   -- video-conferencing?
);

CREATE TABLE IF NOT EXISTS bookings (
    booking_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id  TEXT NOT NULL,
    room_id    TEXT NOT NULL,
    date       TEXT NOT NULL,   -- ISO yyyy-mm-dd
    start      TEXT NOT NULL,   -- HH:MM 24h
    end        TEXT NOT NULL,
    status     TEXT NOT NULL,   -- booked | cancelled
    created_at TEXT NOT NULL,
    idem_key   TEXT UNIQUE      -- prevents duplicate writes (Task 3a)
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id   TEXT PRIMARY KEY,
    account_id  TEXT NOT NULL,
    member_id   TEXT NOT NULL,
    location    TEXT NOT NULL,
    description TEXT NOT NULL,
    status      TEXT NOT NULL,  -- open | cancelled
    created_at  TEXT NOT NULL,
    idem_key    TEXT UNIQUE
);

CREATE TABLE IF NOT EXISTS memory_facts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    member_id  TEXT,            -- NULL => shared fact
    scope      TEXT NOT NULL,   -- 'shared' | 'private'
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    source     TEXT             -- how we learned it
);

CREATE TABLE IF NOT EXISTS memory_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    member_id  TEXT NOT NULL,
    date       TEXT NOT NULL,
    kind       TEXT NOT NULL,   -- booking | ticket | note
    summary    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_actions (
    account_id  TEXT NOT NULL,
    member_id   TEXT NOT NULL,
    kind        TEXT NOT NULL,   -- tool | save_pref
    description TEXT NOT NULL,
    tool        TEXT,
    args_json   TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (account_id, member_id)  -- one in-flight confirmation per member
);
"""


def get_conn(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or CONFIG.abs_db()
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False so the web server (which may dispatch on a
    # different thread than the one that opened the connection) can reuse it.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def reset_db(conn: sqlite3.Connection) -> None:
    for tbl in ("pending_actions", "memory_events", "memory_facts", "tickets", "bookings",
                "rooms", "members", "accounts"):
        conn.execute(f"DROP TABLE IF EXISTS {tbl}")
    conn.commit()
    init_db(conn)


def seed(conn: sqlite3.Connection) -> None:
    """Load a small synthetic dataset: one shared account, two members, rooms."""
    init_db(conn)
    # Shared account (V03): two people share account ACC-100.
    conn.executemany(
        "INSERT OR REPLACE INTO accounts VALUES (?,?,?,?,?)",
        [("ACC-100", "Falcon Team shared desk", "Bengaluru - Prestige Tech Park", "5", "standard")],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO members VALUES (?,?,?)",
        [("MEM-1", "ACC-100", "Aarav"), ("MEM-2", "ACC-100", "Diya")],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO rooms VALUES (?,?,?,?,?)",
        [
            ("R-501", "Kestrel", "5", 4, 1),
            ("R-502", "Merlin", "5", 8, 1),
            ("R-503", "Harrier", "5", 2, 0),
            ("R-601", "Osprey", "6", 12, 1),
            ("R-602", "Kite", "6", 6, 0),
        ],
    )
    conn.commit()


def ensure_seeded(db_path: Path | None = None) -> None:
    conn = get_conn(db_path)
    init_db(conn)
    n = conn.execute("SELECT COUNT(*) AS c FROM rooms").fetchone()["c"]
    if n == 0:
        seed(conn)
    conn.close()
