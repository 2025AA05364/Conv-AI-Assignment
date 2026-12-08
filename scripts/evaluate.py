"""Evaluation harness — produces the comparison numbers for the report.

Sections:
  A. NLU quality (Task 2b): intent accuracy + slot-F1 on a labelled set, with a
     hard-case breakdown (missing details / multi-ask). Compares zero-shot vs few-shot.
  B. ReAct vs baseline (Task 3c): task completion on multi-step cases.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from servicemate.app import start_session                       # noqa: E402
from servicemate.baseline import BaselineAgent                  # noqa: E402
from servicemate.conversation import ConversationState          # noqa: E402
from servicemate.db.database import get_conn, reset_db, seed    # noqa: E402
from servicemate.llm import get_llm                             # noqa: E402
from servicemate.memory.short_term import make_short_term       # noqa: E402
from servicemate.structured import parse_json, recover_step     # noqa: E402

# -- A. NLU labelled set ----------------------------------------------------
NLU_CASES = [
    # (utterance, expected_intent, expected_slots, hard?)
    ("is any room free tomorrow from 2pm to 3pm for 4 people?", "check_availability",
     {"start": "14:00", "end": "15:00", "capacity": 4}, False),
    ("book Kestrel on 2026-01-20 from 10:00 to 11:00", "book_room",
     {"room": "Kestrel", "date": "2026-01-20", "start": "10:00", "end": "11:00"}, False),
    ("book a room", "book_room", {}, True),                          # missing details
    ("cancel booking BK-00000000", "cancel_booking", {"booking_id": "BK-00000000"}, False),
    ("what are my bookings?", "list_bookings", {}, False),
    ("the projector in Kestrel is broken", "raise_ticket", {}, False),
    ("what do you remember about me?", "recall_memory", {}, False),
    ("forget my preference", "forget_memory", {}, False),
    ("I prefer ground-floor rooms", "save_preference", {}, False),
    ("what's the weather tomorrow?", "out_of_scope", {}, False),
    ("book Merlin tomorrow and tell me my bookings", "book_room", {"room": "Merlin"}, True),
    ("hi", "smalltalk", {}, False),
    ("is Osprey free on 2026-02-02 from 09:00 to 10:00?", "check_availability",
     {"room": "Osprey", "date": "2026-02-02", "start": "09:00", "end": "10:00"}, False),
    ("reserve a room for 6 on floor 6 tomorrow 4pm-5pm", "book_room",
     {"capacity": 6, "floor": "6", "start": "16:00", "end": "17:00"}, False),
    ("cancel it", "cancel_booking", {}, True),                       # missing booking id
]

SLOT_KEYS = ("date", "start", "end", "room", "capacity", "floor", "booking_id")


def score_agent_nlu(agent):
    """Score an agent's NLU on NLU_CASES. Returns (score, wrong_cases).
    score = mean(intent_accuracy, slot_f1). Used by the Task 6 optimizer."""
    intent_ok = tp = fp = fn = 0
    wrong = []
    for utt, exp_intent, exp_slots, hard in NLU_CASES:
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
    hard_intent_ok = hard_total = 0
    for utt, exp_intent, exp_slots, hard in NLU_CASES:
        nlu = a._run_nlu(utt)
        if nlu.intent == exp_intent:
            intent_ok += 1
            if hard:
                hard_intent_ok += 1
        if hard:
            hard_total += 1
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
    return {
        "intent_acc": intent_ok / n, "slot_precision": prec, "slot_recall": rec,
        "slot_f1": f1, "hard_intent_acc": (hard_intent_ok / hard_total) if hard_total else None,
    }


# -- B. ReAct vs baseline ---------------------------------------------------
MULTISTEP = [
    ["any room free on 2026-02-02 from 14:00 to 15:00 for 4 people?", "book me one", "yes"],
    ["I need a room on 2026-02-03 from 10:00 to 11:00, book a free one", "yes"],
]


def _run_agent(cls_name, turns):
    conn = get_conn()
    reset_db(conn); seed(conn)
    state = ConversationState(session_id=f"EVAL-{cls_name}", account_id="ACC-100",
                              member_id="MEM-1", session_date="2026-02-01")
    if cls_name == "react":
        from servicemate.agent import Agent
        agent = Agent(state, conn, llm=get_llm())
    else:
        agent = BaselineAgent(state, conn, llm=get_llm())
    for t in turns:
        agent.handle_turn(t)
    booked = conn.execute("SELECT COUNT(*) c FROM bookings WHERE status='booked'").fetchone()["c"]
    conn.close()
    return booked


def eval_react_vs_baseline():
    out = {"react_completed": 0, "baseline_completed": 0, "total": len(MULTISTEP)}
    for turns in MULTISTEP:
        out["react_completed"] += 1 if _run_agent("react", turns) >= 1 else 0
        out["baseline_completed"] += 1 if _run_agent("baseline", turns) >= 1 else 0
    return out


# -- C. Short-term memory ---------------------------------------------------
def eval_short_term():
    transcript = [("user", f"message number {i} with some content about room {i}") for i in range(10)]
    results = {}
    for strat in ("window", "summary"):
        stm = make_short_term(strat, window=4)
        for role, content in transcript:
            stm.add(role, content)
        results[strat] = {"tokens": stm.token_cost(), "forgotten_turns": stm.forgotten_count(),
                          "kept_turns": len(stm.render())}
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
    """Check JSON-valid rate across temperatures for structured (NLU) turns.

    For each temperature, run the same NLU utterance N_REPS times and count
    how many replies parse without needing the recovery path.

    On the mock backend every output is deterministic and always valid → 100%
    at every temperature (expected). Under Gemini, higher temperatures raise
    the malformed rate; this motivates the choice of T=0.1 for NLU/planning.
    """
    from servicemate.structured import parse_json
    N_REPS = 5
    TEMPERATURES = [0.0, 0.1, 0.3, 0.7]
    TEST_UTT = "book Kestrel on 2026-01-20 from 10:00 to 11:00"
    results = {}
    conn = get_conn(); reset_db(conn); seed(conn)
    for temp in TEMPERATURES:
        valid = 0
        for _ in range(N_REPS):
            agent = start_session(member_id="MEM-1", session_date="2026-01-12",
                                  conn=conn, session_id="TEMP")
            agent.llm.chat  # ensure agent is live
            # call LLM directly with the NLU prompt at the given temperature
            msgs = [
                {"role": "system", "content": "Extract intent and entities as JSON."},
                {"role": "user", "content": TEST_UTT},
            ]
            resp = agent.llm.chat(msgs, temperature=temp, purpose="nlu")
            obj = parse_json(resp.text)
            if obj is not None:
                valid += 1
        results[temp] = {"valid_rate": round(valid / N_REPS, 2), "n": N_REPS}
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

    print("\n== B. ReAct vs baseline (Task 3c) ==")
    b = eval_react_vs_baseline()
    print(f"  multi-step cases: {b['total']}")
    print(f"  ReAct completed:    {b['react_completed']}/{b['total']}")
    print(f"  baseline completed: {b['baseline_completed']}/{b['total']}")

    print("\n== C. Short-term memory (Task 4b) ==")
    for strat, r in eval_short_term().items():
        print(f"  {strat:8s} tokens={r['tokens']:4d} kept_turns={r['kept_turns']} "
              f"forgotten={r['forgotten_turns']}")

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
    print(f"  {'temp':>6s} {'json_valid_rate':>16s}  (N={list(t.values())[0]['n']})")
    for temp, r in sorted(t.items()):
        print(f"  {temp:>6.1f} {r['valid_rate']:>16.2f}")
    print("  (mock: always 100% — deterministic; real sweep needs Gemini)")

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
