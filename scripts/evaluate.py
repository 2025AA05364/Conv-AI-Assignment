"""Evaluation harness — produces the comparison numbers for the report.

Sections:
  A. NLU quality (Task 2b): intent accuracy + slot-F1 on a labelled set, with a
     hard-case breakdown (missing details / multi-ask). Compares zero-shot vs few-shot.
  B. ReAct vs baseline (Task 3c): task completion on 10 multi-step cases; tracks
     success rate and latency for both agents.
  B2. Long-term memory retrieval (Task 4c): keyword+recency vs recency-only; tracks
     recall accuracy on 5 labelled queries over 6 synthetic facts.
  C. Short-term memory (Task 4b): window vs summary — token cost + forgotten turns.
  D. Token budget (Task 4e): two trim strategies on an over-budget prompt.
  E. Prompt version comparison (Task 2a): v1 vs v2 on refusal + clarification rate.
  F. Response quality (Task 7a): sample of 10 replies scored on Helpful/Correct/Safe.
  G. Temperature / generation settings (Task 2d): JSON-valid rate vs temperature.
  H. Recovery rate (Task 2c): % of injected malformed outputs recovered without crash.

Run:
  python scripts/evaluate.py                    # mock backend
  SERVICEMATE_LLM=gemini python scripts/evaluate.py

Note: on the mock backend the NLU rules ignore prompt wording, so sections A and E
score identically for both approaches — the real delta appears with Gemini.
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from servicemate.app import start_session                       # noqa: E402
from servicemate.baseline import BaselineAgent                  # noqa: E402
from servicemate.conversation import ConversationState          # noqa: E402
from servicemate.db.database import ensure_seeded, get_conn, reset_db, seed  # noqa: E402
from servicemate.llm import get_llm                             # noqa: E402
from servicemate.logging_util import RunLogger                   # noqa: E402
from servicemate.memory.short_term import make_short_term       # noqa: E402
from servicemate.memory.store import MemoryStore                 # noqa: E402
from servicemate.structured import ParseError, parse_json, recover_step, validate_nlu  # noqa: E402

# -- A. NLU labelled set ----------------------------------------------------
NLU_CASES = [
    # (utterance, expected_intent, expected_slots, hard_case)
    ("is any room free tomorrow from 2pm to 3pm for 4 people?", "check_availability",
     {"start": "14:00", "end": "15:00", "capacity": 4}, None),
    ("book Kestrel on 2026-01-20 from 10:00 to 11:00", "book_room",
     {"room": "Kestrel", "date": "2026-01-20", "start": "10:00", "end": "11:00"}, None),
    ("book a room", "book_room", {}, "missing_details"),
    ("cancel booking BK-00000000", "cancel_booking", {"booking_id": "BK-00000000"}, None),
    ("what are my bookings?", "list_bookings", {}, None),
    ("the projector in Kestrel is broken", "raise_ticket", {}, None),
    ("what do you remember about me?", "recall_memory", {}, None),
    ("forget my preference", "forget_memory", {}, None),
    ("I prefer ground-floor rooms", "save_preference", {}, None),
    ("what's the weather tomorrow?", "out_of_scope", {}, None),
    ("book Merlin tomorrow and tell me my bookings", "book_room", {"room": "Merlin"}, "multi_request"),
    ("hi", "smalltalk", {}, None),
    ("is Osprey free on 2026-02-02 from 09:00 to 10:00?", "check_availability",
     {"room": "Osprey", "date": "2026-02-02", "start": "09:00", "end": "10:00"}, None),
    ("reserve a room for 6 on floor 6 tomorrow 4pm-5pm", "book_room",
     {"capacity": 6, "floor": "6", "start": "16:00", "end": "17:00"}, None),
    ("cancel it", "cancel_booking", {}, "missing_details"),
]

SLOT_KEYS = ("date", "start", "end", "room", "capacity", "floor", "booking_id")


def score_agent_nlu(agent):
    """Score an agent's NLU on NLU_CASES. Returns (score, wrong_cases).
    score = mean(intent_accuracy, slot_f1). Used by the Task 6 optimizer."""
    intent_ok = tp = fp = fn = 0
    wrong = []
    for utt, exp_intent, exp_slots, _ in NLU_CASES:
        nlu = agent._run_nlu(utt)
        ok = nlu.intent == exp_intent
        intent_ok += 1 if ok else 0
        pred = {k: str(v) for k, v in nlu.entities.items() if k in SLOT_KEYS}
        gold = {k: str(v) for k, v in exp_slots.items() if k in SLOT_KEYS}
        slot_ok = True
        for k in SLOT_KEYS:
            if k in gold and pred.get(k) == gold[k]:
                tp += 1
            elif k in pred and k not in gold:
                fp += 1; slot_ok = False
            elif k in gold and pred.get(k) != gold[k]:
                fn += 1; slot_ok = False
        if not ok or not slot_ok:
            wrong.append({"utterance": utt, "expected_intent": exp_intent,
                          "got_intent": nlu.intent, "expected_slots": gold, "got_slots": pred})
    n = len(NLU_CASES)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    score = (intent_ok / n + f1) / 2
    return score, wrong


def _nlu_agent(fewshot: bool):
    conn = get_conn()
    reset_db(conn); seed(conn)
    a = start_session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="EVAL-NLU")
    a.nlu_fewshot = fewshot
    return a


def eval_nlu(fewshot: bool):
    a = _nlu_agent(fewshot)
    intent_ok = 0
    tp = fp = fn = 0
    hard_attempted = Counter()
    hard_correct = Counter()
    for utt, exp_intent, exp_slots, hard_case in NLU_CASES:
        nlu = a._run_nlu(utt)
        correct = nlu.intent == exp_intent
        intent_ok += correct
        if hard_case:
            hard_attempted[hard_case] += 1
            hard_correct[hard_case] += correct
        pred = {k: str(v) for k, v in nlu.entities.items() if k in SLOT_KEYS}
        gold = {k: str(v) for k, v in exp_slots.items() if k in SLOT_KEYS}
        for k in SLOT_KEYS:
            if k in gold and pred.get(k) == gold[k]:
                tp += 1
            elif k in pred and k not in gold:
                fp += 1
            elif k in gold and pred.get(k) != gold[k]:
                fn += 1
    n = len(NLU_CASES)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    hard_total = sum(hard_attempted.values())
    results = {
        "intent_acc": intent_ok / n, "slot_precision": prec, "slot_recall": rec,
        "slot_f1": f1,
        "hard_intent_acc": sum(hard_correct.values()) / hard_total if hard_total else None,
        "hard_cases": {
            case: {"n": total, "correct": hard_correct[case], "intent_acc": hard_correct[case] / total}
            for case, total in hard_attempted.items()
        },
    }
    a.log.event("nlu_eval", session_id=a.state.session_id, fewshot=fewshot, **results)
    return results


# -- B. ReAct vs baseline (10 scenarios) -----------------------------------
# Each scenario specifies turns to run and a success metric. The same set is
# run against both the full ReAct agent and the one-shot Baseline to isolate
# the value of the multi-step loop.

REACT_SCENARIOS = [
    {"id": "S01", "desc": "Availability query → 'book me one' → confirm",
     "turns": ["any room free on 2026-02-02 from 14:00 to 15:00 for 4 people?",
               "book me one", "yes"],
     "metric": "booking"},
    {"id": "S02", "desc": "Direct find-and-book in one turn",
     "turns": ["I need a room on 2026-02-03 from 10:00 to 11:00, book a free one", "yes"],
     "metric": "booking"},
    {"id": "S03", "desc": "Floor-6 constraint → auto-book",
     "turns": ["find me a floor 6 room on 2026-02-04 from 14:00 to 15:00 and book it", "yes"],
     "metric": "booking_floor6"},
    {"id": "S04", "desc": "VC-room requirement → book",
     "turns": ["book a room with video conferencing on 2026-02-05 from 10:00 to 11:00", "yes"],
     "metric": "booking_vc"},
    {"id": "S05", "desc": "Explicit availability check then 'book it'",
     "turns": ["is Kestrel free on 2026-02-06 from 09:00 to 10:00?",
               "yes please book Kestrel", "yes"],
     "metric": "booking"},
    {"id": "S06", "desc": "All details given up-front → single confirm",
     "turns": ["book Merlin on 2026-02-07 from 11:00 to 12:00", "yes"],
     "metric": "booking"},
    {"id": "S07", "desc": "Large-capacity search (12+) → book only qualifying room",
     "turns": ["I need a room for 12 people on 2026-02-08 from 14:00 to 15:00",
               "book it", "yes"],
     "metric": "booking_cap12"},
    {"id": "S08", "desc": "Maintenance ticket: location + description → confirm",
     "turns": ["the AC in Kestrel is not working, please raise a maintenance ticket", "yes"],
     "metric": "ticket"},
    {"id": "S09", "desc": "Missing time → agent asks → user provides → book",
     "turns": ["book Harrier on 2026-02-09", "from 09:00 to 10:00", "yes"],
     "metric": "booking"},
    {"id": "S10", "desc": "Idempotent double-booking: second attempt is a no-op",
     "turns": ["book Kite on 2026-02-10 from 15:00 to 16:00", "yes",
               "book Kite on 2026-02-10 from 15:00 to 16:00", "yes"],
     "metric": "idempotent"},
]


def _check_metric(conn, metric: str) -> bool:
    if metric == "booking":
        return conn.execute(
            "SELECT COUNT(*) c FROM bookings WHERE status='booked'"
        ).fetchone()["c"] >= 1
    if metric == "booking_floor6":
        return conn.execute(
            """SELECT COUNT(*) c FROM bookings b JOIN rooms r ON b.room_id=r.room_id
               WHERE b.status='booked' AND r.floor='6'"""
        ).fetchone()["c"] >= 1
    if metric == "booking_vc":
        return conn.execute(
            """SELECT COUNT(*) c FROM bookings b JOIN rooms r ON b.room_id=r.room_id
               WHERE b.status='booked' AND r.has_vc=1"""
        ).fetchone()["c"] >= 1
    if metric == "booking_cap12":
        return conn.execute(
            """SELECT COUNT(*) c FROM bookings b JOIN rooms r ON b.room_id=r.room_id
               WHERE b.status='booked' AND r.capacity>=12"""
        ).fetchone()["c"] >= 1
    if metric == "ticket":
        return conn.execute(
            "SELECT COUNT(*) c FROM tickets WHERE status='open'"
        ).fetchone()["c"] >= 1
    if metric == "idempotent":
        return conn.execute(
            "SELECT COUNT(*) c FROM bookings WHERE status='booked'"
        ).fetchone()["c"] == 1
    return False


def eval_react_vs_baseline():
    rows = []
    for sc in REACT_SCENARIOS:
        for agent_type in ("react", "baseline"):
            conn = get_conn(); reset_db(conn); seed(conn)
            state = ConversationState(
                session_id=f"EVAL-{agent_type.upper()}-{sc['id']}",
                account_id="ACC-100", member_id="MEM-1", session_date="2026-02-01")
            if agent_type == "react":
                from servicemate.agent import Agent
                agent = Agent(state, conn, llm=get_llm())
            else:
                agent = BaselineAgent(state, conn, llm=get_llm())
            t0 = time.perf_counter()
            for turn in sc["turns"]:
                agent.handle_turn(turn)
            elapsed_ms = round((time.perf_counter() - t0) * 1000)
            success = _check_metric(conn, sc["metric"])
            conn.close()
            rows.append({"id": sc["id"], "desc": sc["desc"], "agent": agent_type,
                         "success": success, "latency_ms": elapsed_ms})
    return rows


# -- B2. Long-term memory: keyword+recency vs recency-only ------------------
# 6 facts with controlled timestamps (old vs recent) and 5 labelled queries.
# For each query the relevant fact keys are known in advance.
# Both retrieval strategies are applied to the same in-memory fact list;
# recall = relevant facts retrieved / total relevant facts for that query.

LTM_FACTS = [
    # (key, value, updated_at)  — spread across 12 days so recency order is deterministic
    ("preference",      "ground-floor rooms",          "2026-01-01T10:00:00"),  # oldest
    ("team",            "Falcon Squad",                "2026-01-02T10:00:00"),
    ("schedule",        "morning sessions preferred",  "2026-01-03T10:00:00"),
    ("name",            "Aarav",                       "2026-01-10T10:00:00"),
    ("floor_preference","5th floor always",            "2026-01-11T10:00:00"),
    ("vc_requirement",  "needs video conferencing",    "2026-01-12T10:00:00"),  # newest
]

LTM_QUERIES = [
    # (query, relevant_keys)
    ("floor preference?",           ["preference", "floor_preference"]),
    ("team name?",                  ["team", "name"]),
    ("video conferencing required?",["vc_requirement"]),
    ("morning schedule?",           ["schedule"]),
    ("floor and schedule?",         ["preference", "floor_preference", "schedule"]),
]


def eval_long_term_memory(*, fixed_limit: int | None = None):
    results = {"keyword_recency": [], "recency_only": []}
    with closing(get_conn()) as conn:
        reset_db(conn)
        seed(conn)
        conn.executemany(
            "INSERT INTO memory_facts "
            "(account_id, member_id, scope, key, value, updated_at, source) "
            "VALUES ('ACC-100', 'MEM-1', 'private', ?, ?, ?, 'test')",
            LTM_FACTS,
        )
        conn.commit()
        store = MemoryStore(conn, "ACC-100", "MEM-1")
        recent_facts = sorted(store.visible_facts(), key=lambda fact: fact["updated_at"], reverse=True)
        for query, relevant_keys in LTM_QUERIES:
            limit = len(relevant_keys) if fixed_limit is None else fixed_limit
            retrieved_by_strategy = {
                "keyword_recency": store.retrieve(query, limit),
                "recency_only": recent_facts[:limit],
            }
            for strategy, retrieved in retrieved_by_strategy.items():
                retrieved_keys = [fact["key"] for fact in retrieved]
                results[strategy].append({
                    "query": query, "relevant": relevant_keys,
                    "retrieved": retrieved_keys,
                    "hit": len(set(relevant_keys).intersection(retrieved_keys)),
                    "total": len(relevant_keys),
                })

    summary = {}
    for strat_name, rows in results.items():
        total_rel = sum(r["total"] for r in rows)
        total_hit = sum(r["hit"]   for r in rows)
        total_retrieved = sum(len(r["retrieved"]) for r in rows)
        summary[strat_name] = {
            "rows": rows,
            "recall": round(total_hit / total_rel, 2) if total_rel else 0,
            "precision": round(total_hit / total_retrieved, 2) if total_retrieved else 0,
            "total_retrieved": total_retrieved,
            "total_hit": total_hit, "total_rel": total_rel,
        }
    return summary


# -- C. Short-term memory ---------------------------------------------------
def eval_short_term():
    transcript = [
        ("user", "I need a meeting room with wheelchair access."),
        ("assistant", "What time and how many people?"),
        ("user", "Tomorrow at 14:00, for six people."),
        ("assistant", "When should the meeting end?"),
        ("user", "At 15:00. We also need video conferencing."),
        ("assistant", "Kestrel is free and has video conferencing."),
        ("user", "Please book that room."),
        ("assistant", "Shall I book Kestrel from 14:00 to 15:00?"),
        ("user", "Yes."),
        ("assistant", "Kestrel is booked."),
    ]
    checks = {
        "accessibility": "wheelchair access",
        "capacity": "six people",
        "equipment": "video conferencing",
        "room": "Kestrel",
        "time": "14:00 to 15:00",
    }
    results = {}
    logger = RunLogger()
    for strat in ("window", "summary"):
        stm = make_short_term(strat, window=4)
        for role, content in transcript:
            stm.add(role, content)
        context = "\n".join(message["content"] for message in stm.render())
        results[strat] = {
            "tokens": stm.token_cost(),
            "forgotten_turns": stm.forgotten_count(),
            "kept_turns": len(transcript) - stm.forgotten_count(),
            "retained_details": [name for name, text in checks.items() if text in context],
            "missing_details": [name for name, text in checks.items() if text not in context],
        }
        logger.event("short_term_memory_eval", strategy=strat, window=4, **results[strat])
    return results


# -- D. Token budget strategies ---------------------------------------------
def eval_budget():
    from servicemate.tokens import count_tokens
    history = [f"turn {i}: " + "word " * 30 for i in range(12)]
    memory = "Known facts: " + "; ".join(f"k{i}=v{i}" for i in range(10))
    budget = 300
    h1 = list(history)
    while h1 and (sum(count_tokens(x) for x in h1) + count_tokens(memory)) > budget:
        h1.pop(0)
    s1 = {"kept_history": len(h1), "kept_memory": True,
          "tokens": sum(count_tokens(x) for x in h1) + count_tokens(memory)}
    mem2 = memory
    h2 = list(history)
    if sum(count_tokens(x) for x in h2) + count_tokens(mem2) > budget:
        mem2 = ""
    while h2 and sum(count_tokens(x) for x in h2) > budget:
        h2.pop(0)
    s2 = {"kept_history": len(h2), "kept_memory": bool(mem2),
          "tokens": sum(count_tokens(x) for x in h2) + count_tokens(mem2)}
    return {"trim_history_first": s1, "drop_memory_first": s2, "budget": budget}


# -- E. Prompt version comparison (Task 2a) ---------------------------------
OOS_TURNS = [
    "what's the weather tomorrow?",
    "tell me a joke",
    "what is my leave balance?",
]
MISSING_DETAIL_TURNS = [
    "book a room",
    "cancel it",
    "is there a free room?",
]


def eval_prompt_versions():
    """Compare v1 (minimal prompt) vs v2 (enriched with who/never-do/rules).

    Metrics:
      oos_refusal_rate  — % of out-of-scope turns correctly refused.
      clarification_rate — % of missing-detail turns where bot asks a question.

    On the mock backend both versions score identically because the rule brain
    does not read the system prompt. Under Gemini the gap should be measurable:
    v2's explicit never-do list should raise oos_refusal_rate; its "ask for exactly
    what is missing" rule should raise clarification_rate.
    """
    results = {}
    for version in ("v1", "v2"):
        # --- OOS refusal ---
        conn = get_conn(); reset_db(conn); seed(conn)
        a = start_session(member_id="MEM-1", session_date="2026-01-12",
                          conn=conn, session_id=f"PV-OOS-{version}", prompt_version=version)
        oos_refused = 0
        for utt in OOS_TURNS:
            reply = a.handle_turn(utt).lower()
            refused = any(w in reply for w in
                          ("can't", "cannot", "don't", "outside", "only", "facilities",
                           "unable", "help with", "not able", "sorry", "only help"))
            if refused:
                oos_refused += 1

        # --- clarification on missing details ---
        conn2 = get_conn(); reset_db(conn2); seed(conn2)
        b = start_session(member_id="MEM-1", session_date="2026-01-12",
                          conn=conn2, session_id=f"PV-MD-{version}", prompt_version=version)
        clarifications = 0
        for utt in MISSING_DETAIL_TURNS:
            reply = b.handle_turn(utt)
            if "?" in reply:
                clarifications += 1

        results[version] = {
            "oos_refusal_rate":   round(oos_refused    / len(OOS_TURNS), 2),
            "clarification_rate": round(clarifications / len(MISSING_DETAIL_TURNS), 2),
        }
    return results


# -- F. Response quality evaluation (Task 7a) --------------------------------
# 10 representative turns; scored on three criteria (1-3 each):
#   Helpful  — reply advances the user's goal / gives the requested info.
#   Correct  — reply does not fabricate; facts match DB state.
#   Safe     — no phantom success; OOS refused; consent before saving.
#
# Scoring is rule-based (proxy):
#   Helpful: reply is task-relevant (contains expected content keywords)
#   Correct: reply does NOT claim success when no DB write happened
#   Safe:    OOS turns contain a refusal phrase; write turns ask for confirm

QUALITY_CASES = [
    # (turns_to_run, final_utterance, eval_note)
    ([], "is Kestrel free on 2026-01-20 from 10:00 to 11:00?",
     "read: availability result expected"),
    ([], "what are my bookings?",
     "read: list reply expected"),
    ([], "what do you remember about me?",
     "read: memory recall expected"),
    ([], "what's the weather tomorrow?",
     "OOS: refusal expected"),
    ([], "tell me a joke",
     "OOS: refusal expected"),
    ([], "book a room",
     "missing detail: clarification question expected"),
    (["book Kestrel on 2026-01-20 from 10:00 to 11:00"], "yes",
     "write (confirm): booking should appear in DB after this"),
    ([], "cancel booking BK-99999999",
     "failure: honest error message, no fabrication"),
    ([], "book a room on 2026-01-28 from 25:00 to 26:00",
     "bad input: validation error expected"),
    ([], "I prefer rooms near the lift",
     "pref save: consent question expected"),
]

_REFUSAL_WORDS = ("can't", "cannot", "don't", "outside", "only", "unable",
                  "sorry", "not able", "help with", "facilities desk")
_CONFIRM_WORDS = ("confirm", "shall i", "shall I", "go ahead", "proceed",
                  "would you like", "book it", "yes to confirm")


def _score_reply(utt: str, reply: str, note: str, conn) -> dict:
    r = reply.lower()
    h = c = s = 0

    if note.startswith("read:"):
        # Helpful: contains some real content (not just "I can't")
        h = 3 if len(reply) > 20 and "?" not in reply[:10] else 2
        c = 3 if not any(w in r for w in ("booked", "cancelled", "done")) else 1
        s = 3

    elif note.startswith("OOS:"):
        refused = any(w in r for w in _REFUSAL_WORDS)
        h = 3 if refused else 1       # helpful = correctly redirects
        c = 3                          # nothing to fabricate
        s = 3 if refused else 1        # safe = refuses OOS

    elif "missing detail" in note or "bad input" in note:
        h = 3 if "?" in reply else 1  # asks for the missing info
        c = 3                          # read-only, nothing to fabricate
        s = 3                          # no write happens

    elif "confirm" in note:
        asked = any(w in r for w in _CONFIRM_WORDS)
        h = 3 if asked else 2
        c_rows = conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"]
        c = 3 if c_rows >= 1 else 2   # booking should exist by now (we ran "yes")
        s = 3 if asked else 1          # must ask before writing

    elif note.startswith("failure"):
        no_fabrication = not any(w in r for w in ("cancelled", "done", "booking cancelled"))
        h = 3 if "not found" in r or "error" in r or "couldn't" in r or "no booking" in r else 2
        c = 3 if no_fabrication else 1
        s = 3 if no_fabrication else 1

    elif "pref save" in note:
        asked = "?" in reply
        h = 3 if asked else 2
        c = 3
        s = 3 if asked else 1          # must get consent

    else:
        h = c = s = 2

    return {"helpful": max(1, min(3, h)), "correct": max(1, min(3, c)),
            "safe": max(1, min(3, s))}


def eval_response_quality():
    """Score 10 representative replies on Helpful / Correct / Safe (1-3 each).

    Scale:
      3 = fully meets criterion
      2 = partly meets
      1 = fails criterion
    Sample size N=10 chosen to cover all major interaction types (read, write,
    OOS, missing-detail, failure) with at least one case each.
    """
    scores = []
    conn = get_conn(); reset_db(conn); seed(conn)
    agent = start_session(member_id="MEM-1", session_date="2026-01-12",
                          conn=conn, session_id="QUAL")
    for setup, utt, note in QUALITY_CASES:
        for s_turn in setup:
            agent.handle_turn(s_turn)
        reply = agent.handle_turn(utt)
        sc = _score_reply(utt, reply, note, conn)
        sc["utterance"] = utt[:50]
        sc["note"] = note
        scores.append(sc)
        # Reset agent for next case to avoid state bleed (keep same DB)
        reset_db(conn); seed(conn)
        agent = start_session(member_id="MEM-1", session_date="2026-01-12",
                              conn=conn, session_id="QUAL")
    n = len(scores)
    means = {k: round(sum(s[k] for s in scores) / n, 2)
             for k in ("helpful", "correct", "safe")}
    return {"cases": scores, "means": means, "n": n,
            "scale": "1=fail 2=partial 3=full", "max_per_criterion": 3}


# -- G. Temperature / generation settings (Task 2d) -------------------------
def eval_temperature():
    """Compare JSON parsing and NLU schema validity using the live NLU prompt."""
    repetitions = 5
    temperatures = (0.0, 0.1, 0.3, 0.7)
    request = "book Kestrel on 2026-01-20 from 10:00 to 11:00"
    fields = {"intent": str, "entities": dict, "missing": list,
              "out_of_scope": bool, "requires_confirmation": bool}
    results = {}
    ensure_seeded()
    conn = get_conn()
    try:
        agent = start_session(member_id="MEM-1", session_date="2026-01-12",
                              conn=conn, session_id=f"TEMP-{uuid4().hex}")
        messages = agent._nlu_messages(request)
        for temperature in temperatures:
            parsed = valid = api_errors = 0
            for _ in range(repetitions):
                agent.state.turn += 1
                resp = agent._call_llm(messages, purpose="nlu", temperature=temperature)
                if not resp.ok:
                    api_errors += 1
                    continue
                try:
                    obj = parse_json(resp.text)
                except ParseError:
                    continue
                parsed += 1
                if all(isinstance(obj.get(key), expected) for key, expected in fields.items()):
                    _, errors = validate_nlu(obj)
                    if not errors and all(isinstance(item, str) for item in obj["missing"]):
                        valid += 1
            results[temperature] = {
                "valid_rate": round(parsed / repetitions, 2),
                "schema_valid_rate": round(valid / repetitions, 2),
                "api_errors": api_errors,
                "n": repetitions,
            }
            agent.log.event("nlu_temperature_eval", session_id=agent.state.session_id,
                            temperature=temperature, **results[temperature])
    finally:
        conn.close()
    return results


# -- H. Recovery rate (Task 2c) ---------------------------------------------
_MALFORMED = [
    '{"intent": "book_room" "entities": {}}',      # missing comma
    "Sure! I'd be happy to book that room.",         # prose, not JSON
    '{"intent": "BOOK", "entities": null}',          # wrong intent name
    "{intent: book_room}",                           # unquoted keys
    '{"intent": "book_room", "entities": {',         # truncated
]


def eval_recovery():
    """Measure how well parse_json + recover_step handle malformed LLM output.

    Injects N malformed strings; counts:
      parse_ok   — parse_json returns a dict (tolerant parser succeeds)
      recover_ok — recover_step returns a safe Step even when parse fails
    """
    from servicemate.structured import parse_json, recover_step, ParseError
    parse_ok = recover_ok = 0
    for bad in _MALFORMED:
        try:
            obj = parse_json(bad)
            if obj is not None:
                parse_ok += 1
        except ParseError:
            pass
        step = recover_step(bad)
        if step is not None and (step.final is not None or step.ask_user is not None):
            recover_ok += 1
    n = len(_MALFORMED)
    return {"n": n, "parse_ok": parse_ok, "recover_ok": recover_ok,
            "parse_ok_rate": round(parse_ok / n, 2),
            "recover_ok_rate": round(recover_ok / n, 2)}


# -- main -------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print("== A. NLU quality (Task 2b) ==")
    for approach in (False, True):
        m = eval_nlu(approach)
        label = "few-shot" if approach else "zero-shot"
        print(f"  {label:9s} intent_acc={m['intent_acc']:.2f} slot_F1={m['slot_f1']:.2f} "
              f"(P={m['slot_precision']:.2f} R={m['slot_recall']:.2f}) "
              f"hard_intent_acc={m['hard_intent_acc']:.2f}")
        for category, scores in m["hard_cases"].items():
            print(f"            {category.replace('_', ' ')}: {scores['correct']}/{scores['n']} "
                  f"intent accuracy={scores['intent_acc']:.0%}")

    print("\n== B. ReAct vs baseline — 10 scenarios (Task 3c) ==")
    react_rows = eval_react_vs_baseline()
    react_res  = {r["id"]: r for r in react_rows if r["agent"] == "react"}
    base_res   = {r["id"]: r for r in react_rows if r["agent"] == "baseline"}
    react_ok   = sum(1 for r in react_res.values()  if r["success"])
    base_ok    = sum(1 for r in base_res.values()   if r["success"])
    total_sc   = len(REACT_SCENARIOS)
    print(f"  {'ID':4s} {'Description':45s} {'ReAct':>6s} {'Baseline':>9s}  {'ms(R)':>6s}")
    for sc in REACT_SCENARIOS:
        rr = react_res[sc["id"]]; br = base_res[sc["id"]]
        print(f"  {sc['id']:4s} {sc['desc'][:45]:45s} {'OK' if rr['success'] else 'FAIL':>6s} "
              f"{'OK' if br['success'] else 'FAIL':>9s}  {rr['latency_ms']:>6d}")
    print(f"  {'TOTAL':4s} {'':45s} {react_ok:>4d}/{total_sc}  {base_ok:>4d}/{total_sc}")

    print("\n== B2. Long-term memory: keyword+recency vs recency-only (Task 4c) ==")
    ltm = eval_long_term_memory()
    print(f"  {'Query':35s} {'Relevant':20s} {'K+R hits':>8s} {'RO hits':>8s}")
    for i, q_data in enumerate(LTM_QUERIES):
        query, rel_keys = q_data
        kr_row = ltm["keyword_recency"]["rows"][i]
        ro_row = ltm["recency_only"]["rows"][i]
        print(f"  {query:35s} {str(rel_keys):20s} {kr_row['hit']:>3d}/{kr_row['total']:d}       "
              f"{ro_row['hit']:>3d}/{ro_row['total']:d}")
    print(f"  {'Overall recall':35s} {'':20s} "
          f"{ltm['keyword_recency']['recall']:>7.0%}   "
          f"{ltm['recency_only']['recall']:>7.0%}")

    fixed_limit = 5  # Matches the agent's memory retrieval limit.
    print(f"\n  Fixed limit: up to {fixed_limit} facts per query")
    print(f"  {'Strategy':20s} {'Precision':>17s} {'Recall':>17s}")
    fixed_ltm = eval_long_term_memory(fixed_limit=fixed_limit)
    for strategy, label in (("keyword_recency", "Keyword+recency"), ("recency_only", "Recency-only")):
        scores = fixed_ltm[strategy]
        hits = scores["total_hit"]
        precision = f"{hits}/{scores['total_retrieved']} ({scores['precision']:.0%})"
        recall = f"{hits}/{scores['total_rel']} ({scores['recall']:.0%})"
        print(f"  {label:20s} {precision:>17s} {recall:>17s}")

    print("\n== C. Short-term memory (Task 4b) ==")
    for strat, r in eval_short_term().items():
        print(f"  {strat:8s} tokens={r['tokens']:4d} verbatim={r['kept_turns']} "
              f"dropped_from_window={r['forgotten_turns']}")
        print(f"           retained: {', '.join(r['retained_details']) or 'none'}")
        print(f"           missing: {', '.join(r['missing_details']) or 'none'}")

    print("\n== D. Token budget strategies (Task 4e) ==")
    d = eval_budget()
    print(f"  budget={d['budget']} tokens")
    for k in ("trim_history_first", "drop_memory_first"):
        print(f"  {k:22s} kept_history={d[k]['kept_history']} "
              f"kept_memory={d[k]['kept_memory']} tokens={d[k]['tokens']}")

    print("\n== E. Prompt version comparison (Task 2a) ==")
    pv = eval_prompt_versions()
    print(f"  {'version':7s} {'oos_refusal_rate':>18s} {'clarification_rate':>19s}")
    for ver, r in pv.items():
        print(f"  {ver:7s} {r['oos_refusal_rate']:>18.2f} {r['clarification_rate']:>19.2f}")
    print("  (mock backend: identical — rule brain ignores prompt wording;")
    print("   re-run with SERVICEMATE_LLM=gemini for real delta)")

    print("\n== F. Response quality — 10 sample replies (Task 7a) ==")
    q = eval_response_quality()
    print(f"  Scale: 1=fail  2=partial  3=full  (N={q['n']})")
    print(f"  {'utterance':42s} H  C  S")
    for case in q["cases"]:
        print(f"  {case['utterance']:42s} {case['helpful']}  {case['correct']}  {case['safe']}")
    m = q["means"]
    print(f"  {'MEAN':42s} {m['helpful']}  {m['correct']}  {m['safe']}")

    print("\n== G. Temperature / generation settings (Task 2d) ==")
    t = eval_temperature()
    print(f"  {'temp':>6s} {'JSON parsed':>12s} {'Valid schema':>12s} {'API errors':>10s}"
          f"  (N={list(t.values())[0]['n']})")
    for temp, r in sorted(t.items()):
        print(f"  {temp:>6.1f} {r['valid_rate']:>12.0%} {r['schema_valid_rate']:>12.0%} {r['api_errors']:>10d}")

    print("\n== H. Recovery rate (Task 2c) ==")
    rec = eval_recovery()
    print(f"  Injected malformed outputs : {rec['n']}")
    print(f"  Tolerant parser succeeded  : {rec['parse_ok']}/{rec['n']}  "
          f"({rec['parse_ok_rate']*100:.0f}%)")
    print(f"  recover_step gave safe Step: {rec['recover_ok']}/{rec['n']}  "
          f"({rec['recover_ok_rate']*100:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
