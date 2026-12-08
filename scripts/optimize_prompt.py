"""Task 6 own improvement — automated prompt optimization (OPRO / GEPA-style).

Inspired by Webinar 1 (DSPy / GEPA / OPRO / TextGrad). Instead of hand-tuning
the NLU instruction, we let the system optimize it:

  evaluate -> reflect on failures -> propose a better instruction -> keep if it
  scores higher (greedy; GEPA's Pareto/population is the richer variant).

The "learning signal" is natural-language feedback (the failing cases), not a
gradient — so no GPU/backprop, matching the webinar's key idea. The reflection
step uses the LLM itself (a stronger reflection model may be set via
OLLAMA_MODEL_ALT); the task LLM runs the candidate instructions.

Run (real gains need a language model):
  SERVICEMATE_LLM=ollama python scripts/optimize_prompt.py --iters 4
  SERVICEMATE_LLM=mock   python scripts/optimize_prompt.py --iters 2   # scaffold only

On the mock backend the NLU rules ignore the instruction text, so the score
will not move — the loop still runs end to end to demonstrate the mechanism.
Save the winning instruction and paste it into agent._run_nlu / a prompt file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import NLU_CASES, score_agent_nlu          # noqa: E402
from servicemate.app import start_session                # noqa: E402
from servicemate.config import CONFIG                     # noqa: E402
from servicemate.db.database import get_conn, reset_db, seed  # noqa: E402
from servicemate.llm import get_llm                       # noqa: E402

SEED_INSTRUCTION = ("Extract the user's request as JSON with keys: intent, "
                    "entities, missing, out_of_scope, requires_confirmation.")


def _agent(instruction: str):
    conn = get_conn()
    reset_db(conn); seed(conn)
    a = start_session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="OPT")
    a.nlu_instruction = instruction
    return a


def reflect_propose(instruction: str, wrong: list[dict], reflection_llm) -> str:
    """GEPA-style reflective mutation: read the failures, propose a better
    instruction. Falls back to the current instruction if parsing fails."""
    if not wrong:
        return instruction
    failures = "\n".join(
        f"- {w['utterance']!r}: expected intent {w['expected_intent']} / slots {w['expected_slots']}, "
        f"got {w['got_intent']} / {w['got_slots']}" for w in wrong[:8])
    prompt = [
        {"role": "system", "content":
            "You improve the INSTRUCTION given to an NLU component that outputs JSON "
            "(intent, entities, missing, out_of_scope, requires_confirmation) for an office "
            "facilities desk assistant. Read the current instruction and its failing cases, "
            "then return ONLY the improved instruction text (no preamble, no JSON, one paragraph)."},
        {"role": "user", "content":
            f"CURRENT INSTRUCTION:\n{instruction}\n\nFAILING CASES:\n{failures}\n\n"
            "Return the improved instruction:"},
    ]
    resp = reflection_llm.chat(prompt, temperature=0.3, purpose="chat")
    cand = (resp.text or "").strip().strip('"')
    return cand if len(cand) > 20 else instruction


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=4)
    args = p.parse_args(argv)

    task_llm = get_llm()
    reflection_llm = get_llm(model=CONFIG.ollama_model_alt) if CONFIG.llm_backend == "ollama" else get_llm()

    best_instr = SEED_INSTRUCTION
    a = _agent(best_instr)
    best_score, wrong = score_agent_nlu(a)
    print(f"seed      score={best_score:.3f}  (failures={len(wrong)})")
    history = [("seed", best_score)]

    for i in range(1, args.iters + 1):
        candidate = reflect_propose(best_instr, wrong, reflection_llm)
        ca = _agent(candidate)
        score, cwrong = score_agent_nlu(ca)
        kept = score > best_score
        print(f"iter {i}    score={score:.3f}  {'KEEP' if kept else 'drop'}")
        history.append((f"iter{i}", score))
        if kept:
            best_instr, best_score, wrong = candidate, score, cwrong

    print(f"\nbest score: {best_score:.3f}  (seed was {history[0][1]:.3f})")
    print("best instruction:\n" + best_instr)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "optimized_nlu_instruction.txt").write_text(best_instr)
    print("\nSaved to logs/optimized_nlu_instruction.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
