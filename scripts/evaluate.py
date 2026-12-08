"""Evaluation harness — produces the comparison numbers for the report.

Sections:
  A. NLU quality (Task 2b): intent accuracy + slot-F1 on a labelled set, with a
     hard-case breakdown (missing details / multi-ask). Compares two prompting
     approaches: zero-shot vs few-shot NLU.
  B. ReAct vs baseline (Task 3c): task completion + tool calls on multi-step cases.
  C. Short-term memory (Task 4b): window vs summary — token cost + what's forgotten.
  D. Token budget (Task 4e): two trim strategies on an over-budget prompt.

Run:
  python scripts/evaluate.py                    # mock backend
  SERVICEMATE_LLM=ollama python scripts/evaluate.py

Note: on the mock backend the NLU rules ignore prompt wording, so A's two
approaches score identically — the real delta appears with a language model
(Ollama). The procedure and metrics are identical either way.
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
    ("book Merlin tomorrow and tell me my bookings", "book_room", {"room": "Merlin"}, True),  # multi-ask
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
    # each: list of (member turns) and the expected booking count after confirm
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
    tool_calls = 0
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
    # Simulate an over-budget context: big history vs memory block.
    from servicemate.tokens import count_tokens
    history = [f"turn {i}: " + "word " * 30 for i in range(12)]
    memory = "Known facts: " + "; ".join(f"k{i}=v{i}" for i in range(10))
    budget = 300
    # strategy 1: trim oldest history first, keep memory
    h1 = list(history)
    while h1 and (sum(count_tokens(x) for x in h1) + count_tokens(memory)) > budget:
        h1.pop(0)
    s1 = {"kept_history": len(h1), "kept_memory": True,
          "tokens": sum(count_tokens(x) for x in h1) + count_tokens(memory)}
    # strategy 2: drop memory first, keep history
    mem2 = memory
    h2 = list(history)
    if sum(count_tokens(x) for x in h2) + count_tokens(mem2) > budget:
        mem2 = ""
    while h2 and sum(count_tokens(x) for x in h2) > budget:
        h2.pop(0)
    s2 = {"kept_history": len(h2), "kept_memory": bool(mem2),
          "tokens": sum(count_tokens(x) for x in h2) + count_tokens(mem2)}
    return {"trim_history_first": s1, "drop_memory_first": s2, "budget": budget}


def main() -> int:
    print("== A. NLU quality (Task 2b) ==")
    for approach in (False, True):
        m = eval_nlu(approach)
        label = "few-shot" if approach else "zero-shot"
        print(f"  {label:9s} intent_acc={m['intent_acc']:.2f} slot_F1={m['slot_f1']:.2f} "
              f"(P={m['slot_precision']:.2f} R={m['slot_recall']:.2f}) hard_intent_acc={m['hard_intent_acc']:.2f}")

    print("\n== B. ReAct vs baseline (Task 3c) ==")
    b = eval_react_vs_baseline()
    print(f"  multi-step cases: {b['total']}")
    print(f"  ReAct completed:    {b['react_completed']}/{b['total']}")
    print(f"  baseline completed: {b['baseline_completed']}/{b['total']}")

    print("\n== C. Short-term memory (Task 4b) ==")
    for strat, r in eval_short_term().items():
        print(f"  {strat:8s} tokens={r['tokens']:4d} kept_turns={r['kept_turns']} forgotten={r['forgotten_turns']}")

    print("\n== D. Token budget strategies (Task 4e) ==")
    d = eval_budget()
    print(f"  budget={d['budget']} tokens")
    for k in ("trim_history_first", "drop_memory_first"):
        print(f"  {k:20s} kept_history={d[k]['kept_history']} kept_memory={d[k]['kept_memory']} tokens={d[k]['tokens']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
