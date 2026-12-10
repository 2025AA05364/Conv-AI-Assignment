"""Task 7(c) evidence should run without changing the configured app data."""
import os
from contextlib import closing
from pathlib import Path
import subprocess
import sys

from servicemate.db.database import get_conn, seed


def test_evidence_preserves_configured_database_and_log(tmp_path):
    db_path = tmp_path / "app.db"
    log_path = tmp_path / "app.log"
    with closing(get_conn(db_path)) as conn:
        seed(conn)
    log_path.write_text('{"kind":"existing_app_event"}\n', encoding="utf-8")
    original_db = db_path.read_bytes()
    original_log = log_path.read_bytes()

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(root / "scripts" / "evidence.py")],
        cwd=root,
        env={
            **os.environ,
            "SERVICEMATE_DB": str(db_path),
            "SERVICEMATE_LOG": str(log_path),
            "SERVICEMATE_LLM": "mock",
        },
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )

    assert db_path.read_bytes() == original_db
    assert log_path.read_bytes() == original_log
    assert result.returncode == 0, result.stdout + result.stderr
    for proof in (
        "bookings in DB before 'yes' = 0",
        "status=booked",
        "assistant reported the problem instead of claiming a cancellation",
        "active bookings after declining = 1",
        "preference=ground-floor rooms",
        "resumed pending on start = True",
        "booking completed after restart; active bookings = 2",
    ):
        assert proof in result.stdout, result.stdout
