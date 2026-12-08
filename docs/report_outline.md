# ServiceMate — Report Outline (Task 7 ≤ 10 pages + appendices)

> First page must carry: team members + **variant calculation** (4 BITS IDs → V03),
> the **GitHub repo link** (tagged `assignment-1`) and the **demo video link**.

Variant: Group 110 → **V03** = Office facilities desk + Challenge #3 Shared account.

## 1. Design (Task 1 — 1 mark)
- 1(a) Service description: users = employees sharing a team account; 3 core
  actions (check availability, book/cancel, raise ticket); never: fake results,
  cross-member private access, out-of-scope help.
- 1(b) Architecture diagram → `docs/architecture.md` (label with file/function names).
- 1(c) Pattern choice table (direct / workflow / router / ReAct) with ≥1 no-agent case.
- 1(d) Lifecycle with real tokens: pull from `logs/run.log` (`lifecycle` + `llm_call`).

## 2. Prompting & structured output (Task 2 — 1.5)
- 2(a) System prompt in `prompts/`; compare **v1 vs v2** (`--prompt v1|v2`) with
  numbers (task success / clarification rate on the scenario set).
- 2(b) Structured output = NLU schema (`structured.py`); compare ≥2 prompting
  approaches (e.g. zero-shot vs few-shot NLU) — metrics: intent accuracy, slot-F1,
  reported separately for hard cases (missing details / multi-ask).
- 2(c) Checking + recovery: `validate_nlu` / `validate_step` / `recover_step` —
  report recovery success rate on malformed outputs.
- 2(d) Generation settings: low temperature for NLU/planning (determinism),
  slightly higher for user-facing phrasing — evidence from runs.
- **Automated prompt optimization (ties to Webinar 1):** optionally optimize the
  NLU/system prompt with an **OPRO/GEPA-style loop** against the scenario set
  (see Task 6 improvement). Report baseline → optimized metric.

## 3. Tools & ReAct (Task 3 — 2)
- 3(a) Tools in `tools/facilities.py`; input validation, ownership check,
  confirmation, idempotency (`idem_key`). Tests: `tests/test_tools.py`.
- 3(b) ReAct loop in `agent._react_loop` with stopping rules (`MAX_REACT_STEPS`);
  dependent calls (availability → book).
- 3(c) Baseline = single-shot (no observe/replan) vs ReAct on multi-step cases;
  metrics: task completion, duplicate-write rate, tool calls per task.
- 3(d) Domain failures + restart: interrupted task continues from saved state
  (DB persists); never claims unachieved success. Tests in `tests/test_agent.py`.

## 4. State & memory (Task 4 — 2)
- 4(a) `ConversationState` (`conversation.py`) — snapshot across turns.
- 4(b) Short-term: `WindowMemory` vs `SummaryBufferMemory` (`memory/short_term.py`)
  — tokens vs what each forgets.
- 4(c) Long-term: `memory/store.py`; alternative ranking (keyword+recency vs
  recency-only in `retrieve`). Changed fact replaces old; forget removes everywhere.
  Sessions run on different dates as fresh starts.
- 4(d) Privacy: consent before save; truthful recall; per-member isolation;
  redaction in `logging_util.py`.
- 4(e) Token budget: `CONTEXT_BUDGET_TOKENS`; `_build_react_prompt` breakdown
  logged under `budget`; trim strategy vs alternative.

## 5. Model, cost & reliability (Task 5 — 0.75)
- 5(a) Compare 2 LLMs (`GEMINI_MODEL` vs `GEMINI_MODEL_ALT`) on quality/latency/
  tokens from the log; recommend one.
- 5(b) One optimisation (e.g. shorter prompt, fewer ReAct steps, caching NLU) —
  measure effect.
- 5(c) Monthly cost from measured tokens × assumed daily workload, before/after.

## 6. Special challenge + own improvement (Task 6 — 0.5)
- Challenge #3 **shared account**, code-level: `memory_facts.scope` + ownership
  checks. Edge case: member A's private fact must not surface for member B
  (`tests/test_memory.py::test_private_facts_not_leaked_across_members`).
- **Own improvement (beyond brief):** automated prompt optimization inspired by
  Webinar 1 (DSPy / **GEPA** / OPRO / TextGrad). Implement a lightweight
  evaluate→reflect→mutate loop that proposes a better NLU/system prompt, scored
  on the scenario set; report baseline vs optimized metric and the one design
  decision it forced. (Keep it dependency-light for the local-LLM setup; DSPy+GEPA
  can be cited as the method, with our own loop shown.)

## 7. Report items (Task 7 — 0.75)
- 7(a) Response-quality eval: criteria + scale + sample size, justified.
- 7(b) Failure analysis + lessons, with log lines as proof.
- 7(c) Evidence appendix — must include: confirmation before a change, recovery
  from a failure, memory after a restart.

## 8. Demo video + contribution (Task 8 — 1.5, individual)
12–20 min; each member shows commits, one design decision, runs their component,
describes a problem solved.

## Contribution matrix (one row per student)
| BITS ID | Owned part | Files / functions | Commits / PRs | Video timestamps |
|---|---|---|---|---|
| … | Tools & ReAct | `tools/`, `agent._react_loop` | … | … |
| … | Memory & privacy | `memory/`, `logging_util` | … | … |
| … | Prompting & structured output | `prompts/`, `structured.py` | … | … |
| … | Eval, cost, challenge | `scripts/run_scenarios.py`, `tests/` | … | … |

## AI assistance disclosure
State where AI assistance was used; every member must be able to explain and
reproduce their work.
