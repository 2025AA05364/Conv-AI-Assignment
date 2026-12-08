import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from servicemate.db.database import get_conn, reset_db, seed  # noqa: E402


@pytest.fixture()
def conn(tmp_path):
    """A fresh, seeded, isolated SQLite DB per test."""
    db = tmp_path / "test.db"
    c = get_conn(db)
    reset_db(c)
    seed(c)
    yield c
    c.close()
