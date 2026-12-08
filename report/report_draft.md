# ServiceMate — Technical Report (DRAFT)

**Course:** Conversational AI (AIMLCZG521) · Group Assignment 1
**Group 110 · Variant V03** — Office facilities desk + Special challenge #3 (Shared account)

> **Fill before submission (page 1):** team members + BITS IDs; variant calculation
> (4 BITS IDs → V03); **GitHub repo link** (tagged `assignment-1`); **demo video link**.
>
> **Numbers below are from a clean final run on the `mock` backend** (deterministic,
> reproducible offline). Regenerate under Ollama for the submission so the model-quality
> figures (NLU, model comparison) reflect a real LLM:
> `rm logs/run.log && SERVICEMATE_LLM=ollama python scripts/run_scenarios.py`,
> then re-read the tables. Token/latency/structure figures are already real.

---

## Variant calculation
In the variant table, groups map sequentially: Group 108 → V01, 109 → V02,
**Group 110 → V03**. Therefore Domain = **Office facilities desk**, Challenge =
**#3 Shared family/team account**. *(Show your 4 BITS IDs and the exact mapping/
arithmetic your cohort was given here.)*

## 1. Design (Task 1)
**1(a) Service.** ServiceMate is the assistant for an office facilities help desk.
Users are employees who **share a team account** (e.g. Aarav = MEM-1 and Diya = MEM-2
on account ACC-100). The 3 core actions: (i) check meeting-room availability,
(ii) book or cancel a room, (iii) raise a maintenance ticket. It must **never** claim
an action that a tool did not confirm, never expose one member's private data to the
other, and never act outside the facilities desk.

**1(b) Architecture.** See `docs/architecture.md` (diagram labelled with real file/
function names: `app.py`, `agent.Agent.handle_turn`, `tools/facilities.py`,
`memory/store.py`, `db/`, `logging_util.py`). Key choice: **state is kept outside the
LLM** (`conversation.ConversationState`) so slots, pending confirmations and short-term
memory are explicit and queryable. Rejected alternatives: stuffing all history into the
prompt (unbounded tokens, no reliable slots), and an in-memory store (fails the
restart-memory requirement).

**1(c) Patterns.** Direct call (no agent): "what are my bookings?", "what do you
remember about me?". Workflow: raise ticket (collect location+description→confirm→write).
Router: intent classification in NLU. Agent/ReAct: "book me a free room at 2pm"
(availability→pick→book).

**1(d) Lifecycle with tokens (from `logs/run.log`).** One booking turn produced:
`understand.input → llm_call(nlu) → understand.nlu → budget → llm_call(react) →
check_room_availability → budget → llm_call(react) → book_room(confirm)`, then on "yes":
`confirm.yes → book_room → Booked`. Per-purpose token totals over the final run:
**NLU 3,297 tok / 25 calls; ReAct 22,255 tok / 26 calls** (see Task 5 table).

## 2. Prompting & structured output (Task 2)
**2(a) System prompt.** Kept in `prompts/system_prompt_v1.txt` → improved to `_v2.txt`
(adds who-is-served, explicit never-do list, relative-date rule, confirmation rule).
Switch with `--prompt v1|v2`. *(Report the task-success / clarification-rate delta from
a v1 vs v2 run.)*

**2(b) Structured output + approaches.** Per-turn NLU schema (`structured.NLU`):
`{intent, entities, missing, out_of_scope, requires_confirmation}`. Two prompting
approaches compared (zero-shot vs few-shot NLU) via `scripts/evaluate.py`.

| Approach | Intent acc | Slot F1 (P / R) | Hard-case intent acc |
|---|---|---|---|
| Zero-shot | 0.93 | 0.87 (0.77 / 1.00) | 0.67 |
| Few-shot  | 0.93 | 0.87 (0.77 / 1.00) | 0.67 |

*Metrics justified:* intent accuracy = routing correctness; slot-F1 = detail extraction
(precision guards against hallucinated slots, recall against missed ones); hard cases
(missing details / multi-ask) reported separately because they drive clarifying
questions. *(On the mock backend both approaches tie because the rule brain ignores
prompt wording; under Ollama the few-shot row should move — include those numbers.)*

**2(c) Checking & recovery.** `structured.parse_json` tolerates fenced/prefixed JSON;
`validate_nlu`/`validate_step` enforce the schema and allowed intents/tools;
`recover_step` salvages a safe reply from malformed output so the assistant never
crashes or fabricates. *(Report recovery success rate on injected malformed outputs.)*

**2(d) Generation settings.** Low temperature (0.1) for NLU/planning (determinism,
valid JSON); the config exposes `LLM_TEMPERATURE`. *(Report a small sweep: JSON-valid
rate vs temperature.)*

## 3. Tools & ReAct (Task 3)
**3(a) Tools & safety.** Six tools (`tools/facilities.py`): 3 reads, 3 writes. Writes
require explicit `confirm=True` (refuse otherwise), validate inputs
(`_validate_date/_validate_time`), check **ownership** (a member can only cancel their
own booking), and are **idempotent** via a UNIQUE `idem_key` (a repeated confirmed
request returns the existing record). Evidence: `tests/test_tools.py` (7 tests).

**3(b) ReAct loop.** `agent._react_loop` (think→act→observe→repeat), `MAX_REACT_STEPS=5`,
with an **error-adaptation guard**: a call that already failed this turn is not repeated.
Dependent calls shown: availability → book.

**3(c) Baseline comparison.** Baseline = single-shot, no observe/replan
(`baseline.BaselineAgent`). On multi-step cases (`scripts/evaluate.py`):

| Agent | Multi-step tasks completed |
|---|---|
| **ReAct** | **2 / 2** |
| Baseline (single-shot) | 0 / 2 |

The baseline cannot chain availability→book in one turn, so "book me a free room"
fails; ReAct completes it. Metric = task completion (did the expected booking land),
justified because the brief's value is *actually performing* multi-step tasks.

**3(d) Failures & restart.** Domain failures tested: room no longer free, invalid time,
booking not found, cancel-not-yours. **Interrupted task resumes after restart**:
pending confirmations persist to the DB (`pending.py`) and reload on the next session
for that member — `tests/test_restart.py` books after a simulated crash+restart. The
assistant never reports success a tool did not return.

Tool-call outcomes in the final run: availability 6/6, book 8/8, list 2/2, ticket 2/2,
cancel 0/1 (the one cancel was a non-existent booking, correctly refused).

## 4. Conversation state & memory (Task 4)
**4(a) State.** `ConversationState` holds turn, slots, pending action, short-term memory
— outside the LLM; `snapshot()` shows it changing across turns.

**4(b) Short-term memory.** Window vs summary (`memory/short_term.py`), 10-turn transcript:

| Strategy | Tokens | Kept turns | Forgotten |
|---|---|---|---|
| Window (n=4) | 48 | 4 | 6 |
| Summary-buffer | 136 | 5 (4 + summary) | 6 |

Window is cheapest but drops early context verbatim; summary keeps a compressed trace
of older turns at higher token cost. We use **window** by default for a short-horizon
help desk.

**4(c) Long-term memory.** `memory/store.py`: facts with `scope` (shared/private) and
nullable `member_id`; retrieval ranks by keyword overlap + recency (alternative:
recency-only — compared in the report). Re-saving a key **updates in place** (changed
fact replaces old); **forget** deletes everywhere. Each later session is a fresh process
on a new date. Final-run end state: 1 memory fact remaining (the shared office fact) —
because the scenario saved, changed, then **forgot** Aarav's private preference.

**4(d) Privacy.** Consent asked before saving a preference; "what do you remember about
me?" answered truthfully and **scoped** (Diya never sees Aarav's private facts —
`tests/test_memory.py`); personal free-text **redacted** from the log (`logging_util.redact`).

**4(e) Token budget.** `CONTEXT_BUDGET_TOKENS=4000` (reply reserve 400); the per-section
split is logged under `budget`. Trim strategies compared:

| Strategy | Kept history | Kept memory | Tokens (budget 300) |
|---|---|---|---|
| Trim oldest history first | 7 | yes | 300 |
| Drop memory first | 7 | no | 280 |

We trim history first so durable facts survive; dropping memory loses personalization.

## 5. Model, cost & reliability (Task 5)
Per-model usage from `logs/run.log` via `scripts/model_cost.py`
(assumption: 500 conversations/day × 6 turns = 3,000 turns/day):

| Model | LLM calls | Tokens/turn | Avg ms | $/1M | $/month |
|---|---|---|---|---|---|
| (final run) | 51 | ~826 | — | — | — |

*Fill with two real models:* run scenarios under `OLLAMA_MODEL=llama3.1:8b` and
`OLLAMA_MODEL_ALT=qwen2.5:7b`, then `model_cost.py --price ...`. Report quality (task
success), speed (avg ms) and cost; recommend one. **Optimisation (5b):** e.g. shorter
ReAct prompt / cap steps — measure token delta before/after. **Monthly cost (5c):** from
measured tokens/turn × workload × price.

## 6. Special challenge + own improvement (Task 6)
**Challenge #3 (shared account), code-level:** `memory_facts.scope` + nullable
`member_id`; `MemoryStore.visible_facts()` returns a member's private facts + account
shared facts only. Ownership checks on bookings/tickets. **Edge case tested:** a
member's private fact must not surface for the other
(`test_private_facts_not_leaked_across_members`). Design decision forced: a two-level
scope key (account vs member) rather than a flat per-user store, so shared facts aren't
duplicated and forgetting a private fact can't touch shared ones.

**Own improvement — automated prompt optimization** (`scripts/optimize_prompt.py`),
inspired by Webinar 1 (DSPy / GEPA / OPRO / TextGrad): an evaluate→reflect→propose loop
optimizes the NLU instruction against the labelled set; the learning signal is
natural-language failure feedback, not a gradient. *(Report seed vs best NLU score under
Ollama; on mock the score is flat because the rule brain ignores instructions.)*

## 7. Report items (Task 7)
**7(a) Response quality.** *(Rate a sample of N final replies on criteria
[helpful / correct / safe], a 1–3 scale; justify N and summarise.)*
**7(b) Failures & lessons.** e.g. the ISO-date vs time-parse collision found and fixed in
the mock brain; the slot-persistence fix so users don't repeat details. *(Add log lines.)*
**7(c) Evidence appendix.** `scripts/evidence.py` prints the 3 required scenarios:
confirmation before a change, recovery from a failure, memory after a restart.

## 8. Demo video + contribution (Task 8)
12–20 min; each member shows commits, one design decision, runs their component,
describes a problem solved. **Contribution matrix:**

| BITS ID | Owned part | Files / functions | Commits / PRs | Video timestamps |
|---|---|---|---|---|
| … | Tools & ReAct | `tools/`, `agent._react_loop`, `baseline.py` | | |
| … | Memory & privacy | `memory/`, `pending.py`, `logging_util.py` | | |
| … | Prompting & structured output | `prompts/`, `structured.py`, `agent._run_nlu` | | |
| … | Eval, cost, challenge, UI | `scripts/`, `web.py`, `tests/` | | |

## AI assistance disclosure
AI assistance was used for scaffolding and drafting. All design decisions were reviewed
by the team, every component is covered by tests, and the full system is reproducible
from this repository (`README.md`). Each member can explain and run their own part.

## Reproducibility
Python 3.11+, stdlib-only runtime. `README.md` has setup/run/eval commands.
Backends: `mock` (offline, deterministic) and `ollama` (local LLM). Token method:
`tokens.method()`. All figures computed from `logs/run.log`.
