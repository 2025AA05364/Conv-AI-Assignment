"""Task 4 evidence: shared/private separation, change, forget, persistence."""
from contextlib import closing

import pytest

from servicemate.app import start_session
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


def test_retrieval_ignores_query_punctuation_and_respects_member_scope(conn):
    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")
    aarav.save_fact("team", "Falcon Squad", scope="shared")
    aarav.save_fact("name", "Aarav", scope="private")

    assert {fact["key"] for fact in aarav.retrieve("team name?", limit=2)} == {"team", "name"}
    assert [fact["key"] for fact in diya.retrieve("team name?", limit=2)] == ["team"]


def test_retrieval_falls_back_to_recent_visible_facts_without_keyword_matches(conn):
    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")
    aarav.save_fact("alpha", "Older preference", scope="private")
    aarav.save_fact("zulu", "Newer preference", scope="shared")
    diya.save_fact("bravo", "Newest preference", scope="private")
    conn.executemany(
        "UPDATE memory_facts SET updated_at = ? WHERE key = ?",
        [("2026-01-01", "alpha"), ("2026-01-02", "zulu"), ("2026-01-03", "bravo")],
    )

    assert [fact["key"] for fact in aarav.retrieve("parking?", limit=1)] == ["zulu"]
    assert [fact["key"] for fact in aarav.retrieve("parking?", limit=3)] == ["zulu", "alpha"]
    assert [fact["key"] for fact in aarav.retrieve("alpha", limit=2)] == ["alpha"]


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


@pytest.mark.parametrize("forgotten", ["quiet rooms", "video conferencing"])
def test_forget_only_matching_scope_after_restart(tmp_path, forgotten):
    db = tmp_path / "scoped-forget.db"
    with closing(get_conn(db)) as conn:
        reset_db(conn)
        seed(conn)
        aarav = MemoryStore(conn, "ACC-100", "MEM-1")
        diya = MemoryStore(conn, "ACC-100", "MEM-2")
        aarav.save_fact("preference", "quiet rooms", scope="private")
        aarav.save_fact("preference", "video conferencing", scope="shared")
        diya.save_fact("preference", "window seats", scope="private")
        agent = start_session(member_id="MEM-1", backend="mock", conn=conn)
        reply = agent.handle_turn(f"Forget {forgotten}")
        assert "1 item(s)" in reply

    with closing(get_conn(db)) as conn:
        aarav = start_session(member_id="MEM-1", backend="mock", conn=conn)
        diya = start_session(member_id="MEM-2", backend="mock", conn=conn)
        aarav_recall = aarav.handle_turn("What do you remember about me?")
        diya_recall = diya.handle_turn("What do you remember about me?")
        assert forgotten not in aarav_recall
        assert "quiet rooms" not in diya_recall
        assert "window seats" in diya_recall
        assert "window seats" not in aarav_recall
        if forgotten == "quiet rooms":
            assert "video conferencing" in aarav_recall
            assert "video conferencing" in diya_recall
        else:
            assert "quiet rooms" in aarav_recall
            assert forgotten not in diya_recall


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


def test_short_term_summary_stays_bounded():
    stm = make_short_term("summary", window=4)
    messages = [f"Message {i}: " + "room details " * 30 for i in range(30)]
    for message in messages:
        stm.add("user", message)
        assert len(stm.summary) <= stm.MAX_SUMMARY_CHARS

    summary, *recent = stm.render()
    assert "Message 25:" in summary["content"]
    assert "Message 0:" not in summary["content"]
    assert [message["content"] for message in recent] == messages[-4:]
    assert stm.forgotten_count() == 26


def test_member_cannot_forget_another_members_private_fact_with_same_key(conn):
    """V03 regression: forgetting a private key affects only the requester."""

    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")

    # Same key, different private values.
    aarav.save_fact(
        "preference", "ground-floor rooms", scope="private"
    )
    diya.save_fact(
        "preference", "window-side rooms", scope="private"
    )

    # Diya asks to forget her own preference.
    deleted = diya.forget("preference", scope="private")

    assert deleted == 1

    diya_private = [
        f["value"] for f in diya.visible_facts()
        if f["key"] == "preference" and f["scope"] == "private"
    ]

    aarav_private = [
        f["value"] for f in aarav.visible_facts()
        if f["key"] == "preference" and f["scope"] == "private"
    ]

    # Diya's preference should be deleted.
    assert diya_private == []

    # Aarav's preference must remain untouched.
    assert aarav_private == ["ground-floor rooms"]


def test_forget_my_preference_does_not_delete_shared_fact_with_same_key(conn):
    """A member's personal forget request must not erase account-wide data."""
    from servicemate.app import start_session

    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")
    aarav.save_fact("preference", "ground-floor rooms", scope="private")
    aarav.save_fact("preference", "quiet rooms for the team", scope="shared")

    agent = start_session(member_id="MEM-1", backend="mock", conn=conn)
    reply = agent._do_forget("forget my preference")

    assert "1 item(s)" in reply
    aarav_values = {(f["scope"], f["value"]) for f in aarav.visible_facts()
                    if f["key"] == "preference"}
    diya_values = {(f["scope"], f["value"]) for f in diya.visible_facts()
                   if f["key"] == "preference"}
    assert aarav_values == {("shared", "quiet rooms for the team")}
    assert diya_values == {("shared", "quiet rooms for the team")}


def test_forget_our_shared_fact_preserves_members_private_facts(conn):
    """An explicit shared forget removes the shared copy, not private copies."""
    from servicemate.app import start_session

    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")
    aarav.save_fact("office", "Prestige Tech Park", scope="shared")
    aarav.save_fact("office", "quiet corner near window", scope="private")
    diya.save_fact("office", "near the pantry", scope="private")

    agent = start_session(member_id="MEM-1", backend="mock", conn=conn)
    reply = agent._do_forget("forget our office")

    assert "1 item(s)" in reply
    assert not any(f["scope"] == "shared" and f["key"] == "office"
                   for f in aarav.visible_facts())
    assert any(f["value"] == "quiet corner near window" for f in aarav.visible_facts())
    assert any(f["value"] == "near the pantry" for f in diya.visible_facts())


def test_forget_fact_deletes_only_requesting_members_private_fact(conn):
    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")
    aarav.save_fact("preference", "ground-floor rooms", scope="private")
    diya.save_fact("preference", "window-side rooms", scope="private")
    aarav_id = conn.execute(
        "SELECT id FROM memory_facts WHERE member_id='MEM-1' AND key='preference'"
    ).fetchone()["id"]

    assert diya.forget_fact(aarav_id) is False
    assert aarav.forget_fact(aarav_id) is True
    assert any(f["value"] == "window-side rooms" for f in diya.visible_facts())
    assert not any(f["value"] == "ground-floor rooms" for f in aarav.visible_facts())


def test_forget_fact_shared_memory_is_explicitly_account_wide(conn):
    aarav = MemoryStore(conn, "ACC-100", "MEM-1")
    diya = MemoryStore(conn, "ACC-100", "MEM-2")
    aarav.save_fact("office", "Prestige Tech Park", scope="shared")
    shared_id = conn.execute(
        "SELECT id FROM memory_facts WHERE scope='shared' AND key='office'"
    ).fetchone()["id"]

    assert diya.forget_fact(shared_id) is True
    assert not any(f["key"] == "office" for f in aarav.visible_facts())
    assert not any(f["key"] == "office" for f in diya.visible_facts())
