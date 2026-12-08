"""Task 4 evidence: shared/private separation, change, forget, persistence."""
from servicemate.db.database import get_conn, reset_db, seed
from servicemate.memory.store import MemoryStore
from servicemate.memory.short_term import make_short_term


def test_private_facts_not_leaked_across_members(conn):
    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")
    aarav.save_fact("preference", "ground-floor rooms", scope="private")
    aarav.save_fact("office", "Prestige Tech Park", scope="shared")

    aarav_keys = {f["key"] for f in aarav.visible_facts()}
    diya_keys = {f["key"] for f in diya.visible_facts()}
    assert "preference" in aarav_keys          # own private fact visible
    assert "preference" not in diya_keys        # not leaked to the other member
    assert "office" in diya_keys                # shared fact visible to both


def test_changed_fact_replaces_old(conn):
    m = MemoryStore(conn, "ACC-100", "MEM-1")
    m.save_fact("preference", "ground-floor", scope="private")
    m.save_fact("preference", "video-conf rooms", scope="private")
    vals = [f["value"] for f in m.visible_facts() if f["key"] == "preference"]
    assert vals == ["video-conf rooms"]        # exactly one, updated in place


def test_forget_removes_everywhere(conn):
    m = MemoryStore(conn, "ACC-100", "MEM-1")
    m.save_fact("preference", "window seat", scope="private")
    assert m.forget("preference") == 1
    assert all(f["key"] != "preference" for f in m.visible_facts())
    assert m.forget("preference") == 0          # idempotent


def test_memory_survives_restart(tmp_path):
    db = tmp_path / "persist.db"
    c1 = get_conn(db); reset_db(c1); seed(c1)
    MemoryStore(c1, "ACC-100", "MEM-1").save_fact("preference", "quiet rooms", scope="private")
    c1.close()
    # fresh process would re-open the same file:
    c2 = get_conn(db)
    facts = MemoryStore(c2, "ACC-100", "MEM-1").visible_facts()
    c2.close()
    assert any(f["key"] == "preference" and f["value"] == "quiet rooms" for f in facts)


def test_recall_is_truthful_and_scoped(conn):
    MemoryStore(conn, "ACC-100", "MEM-1").save_fact("preference", "aisle", scope="private")
    text_diya = MemoryStore(conn, "ACC-100", "MEM-2").recall_text()
    assert "aisle" not in text_diya             # Diya cannot see Aarav's private fact


def test_short_term_window_forgets_oldest():
    stm = make_short_term("window", window=2)
    for i in range(5):
        stm.add("user", f"msg{i}")
    rendered = [m["content"] for m in stm.render()]
    assert rendered == ["msg3", "msg4"]
    assert stm.forgotten_count() == 3
