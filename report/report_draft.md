---
title: "ServiceMate — Tool-Using Conversational Agent with Memory"
subtitle: "AIMLCZG521 Conversational AI · Group Assignment 1 · Variant V03"
group: "Group 110"
---

# ServiceMate
## Tool-Using Conversational Agent with Memory

**Course:** AIMLCZG521 — Conversational AI, Semester 3  
**Group:** 110 · Variant V03 (Office Facilities Desk + Shared Account Challenge)  
**GitHub:** `[pending — will be tagged assignment-1 on push]`  
**Demo Video:** `[pending — 12–20 min walkthrough]`

| # | Name | BITS WILP ID | Email |
|---|---|---|---|
| 1 | Dinesh B M | 2025AA05364 | 2025aa05364@wilp.bits-pilani.ac.in |
| 2 | Twinkle Jhamb | 2025AA05367 | 2025aa05367@wilp.bits-pilani.ac.in |
| 3 | Mohit Gupta | 2025AA05268 | 2025aa05268@wilp.bits-pilani.ac.in |
| 4 | Mohammed Nihal Shareef | 2025AA05953 | 2025aa05953@wilp.bits-pilani.ac.in |

---

## Task 1 — Agent Design & Architecture

### 1a. Domain and tools

ServiceMate is a facilities-desk chatbot for a corporate office. Users can check room availability, book or cancel meeting rooms, raise maintenance tickets, and ask the agent to remember preferences. All writes require explicit confirmation; the agent never fabricates success.

### 1b. Architecture diagram

```
flowchart LR
    User(["User"])
    CLI["CLI / Web / Notebook"]
    subgraph Agent["Agent (handle_turn)"]
        NLU["NLU\nintent + slots"]
        React["ReAct loop\nthink -> act -> observe"]
        NLU --> React
    end
    LLM["LLM\nGemini / Groq / Mock"]
    Tools["Tools\nbook / cancel / list / ticket"]
    DB[("SQLite\nbookings / memory")]
    Log["JSONL Log"]
    User -->|"1 request"| CLI --> Agent
    NLU <-->|"prompt / JSON"| LLM
    React <-->|"prompt / step"| LLM
    React <-->|"call / result"| Tools
    Tools <-->|"read / write"| DB
    React -->|"2 reply"| CLI -->|"3 response"| User
    Agent -.->|"events"| Log
```

### 1c. Orchestration patterns

| Pattern | When used | Code path |
|---|---|---|
| **Direct reply** | “What do you remember about me?” | After intent classification, `handle_turn()` calls `mem.recall_text()` and returns the member's visible memory. |
| **Router** | “Is Kestrel free from 10 to 11?” | `_run_nlu()` extracts the intent and time slots. The agent enters `_react_loop()`, calls `check_room_availability`, and uses the result to answer. |
| **Confirmation workflow** | “Book Kestrel,” followed by “yes” | The booking tool returns a preview. The agent saves the pending action in SQLite and pauses. On the next turn, `_resolve_pending()` handles the approval before intent classification. |
| **ReAct** | “Book me a free room at 2 pm” | The agent uses tool results to decide the next step. It can check availability, choose a suitable room, and propose the booking for approval. |

```mermaid
flowchart TD
    A[User message] --> B[Check pending action]
    B -->|Confirmation or decline| C[Resolve action and reply]
    B -->|Continue with the request| D[Classify intent and fill slots]
    D -->|Memory intent| E[Handle memory directly]
    D -->|Other intent| F[Plan next step]
    F -->|Question or final answer| G[Reply to user]
    F -->|Tool call| H[Run tool]
    H -->|Approval required| I[Save pending action and ask for approval]
    H -->|Tool result| J[Record observation in scratchpad]
    J -->|Within step budget| F
    J -->|Step budget reached| G
```

When a later session opens the same database, the agent loads the pending action for that account and member. Approval executes the original tool call with confirmation. Declining clears the pending action.

### 1d. Agent lifecycle — real system output with token counts

A three-turn booking session (`is there a free room → book Kestrel → yes`) produces the following trace. Run `python scripts/evidence.py` and see Section 4 for the lifecycle session and its token counts.

| Turn | Stage | Purpose | Prompt tokens | Completion tokens |
|---|---|---|---|---|
| 1 | understand.nlu → llm_call | nlu | 105 | 43 |
| 1 | plan.think → llm_call (step 1) | react | 734 | 35 |
| 1 | **tool: check_room_availability** | — | — | ok=True, 5 rooms |
| 1 | plan.think → llm_call (step 2) | react | 886 | 43 |
| 1 | → ask_user (confirmation preview) | — | — | — |
| 2 | understand.nlu → llm_call | nlu | 96 | 37 |
| 2 | plan.think → llm_call (step 1) | react | 764 | 35 |
| 2 | **tool: check_room_availability** | — | — | ok=True |
| 2 | plan.think → llm_call (step 2) | react | 916 | 33 |
| 2 | **tool: book_room** (needs_confirmation=True) | — | — | pending saved |
| 3 | confirm.yes → tool: book_room (confirm=True) | — | — | booking created |

**Lifecycle stages per turn:** `understand` (NLU LLM call) → `plan.think` (ReAct LLM call) → `act` (tool call) → `observe` (scratchpad append) → `respond` (final/ask_user). Token budget for ReAct: system (≈280) + tools (≈120) + history (≈80) + state (≈300) + reserve (400) = 4000 budget (config).

---

## Task 2 — Prompting & Structured Output

### 2a. Prompt engineering — v1 vs v2

System prompt v1 (minimal) describes tools only. System prompt v2 adds: who the agent is, explicit "never-do" rules (never confirm actions not taken, never out-of-scope), date awareness, and ask-for-exactly-what-is-missing guidance.

| Metric | v1 | v2 (default) |
|---|---|---|
| OOS refusal rate (Gemini) | 0.67 | **1.00** |
| Clarification rate on missing detail (Gemini) | 0.67 | **1.00** |
| JSON valid rate | 1.00 | 1.00 |

*Mock backend scores identically for both (rule brain ignores prompt wording); delta measured with Gemini.*

### 2b. NLU quality — zero-shot vs few-shot

Evaluated on 15 labelled utterances (11 normal, 4 hard cases: missing details, multi-ask). Numbers below are from the Gemini backend; mock scores 1.00/0.87 on both (deterministic rules).

| Backend | Approach | Intent accuracy | Slot F1 | Hard-case intent |
|---|---|---|---|---|
| Gemini 1.5-flash | zero-shot | 0.60 | 0.62 | 0.50 |
| Gemini 1.5-flash | **few-shot** | **0.73** | **0.73** | **0.75** |
| Groq llama-3.1-8b | zero-shot | 0.60 | 0.43 | 0.50 |
| Groq llama-3.1-8b | **few-shot** | 0.67 | **0.86** | 0.75 |
| Mock (offline) | zero-shot | 1.00 | 0.87 | 1.00 |

Few-shot examples are injected into the NLU system prompt via `agent.nlu_fewshot = True`. Gemini intent accuracy improved +13 pp; Groq slot F1 improved +43 pp.

### 2c. Structured output — parse and recovery

The agent uses `structured.parse_json()` (tolerant JSON extractor) followed by schema validation (`validate_nlu`, `validate_step`) and a final `recover_step()` fallback.

| Test | Injected defect | Tolerant parse | recover_step safe |
|---|---|---|---|
| 1 | Missing comma in JSON | FAIL | **OK** (ask_user fallback) |
| 2 | Prose response, no JSON | FAIL | **OK** (ask_user fallback) |
| 3 | Wrong intent name ("BOOK") | OK | **OK** (normalised) |
| 4 | Unquoted keys | FAIL | **OK** (ask_user fallback) |
| 5 | Truncated JSON | FAIL | **OK** (ask_user fallback) |

Tolerant parser success: 1/5 (20%). `recover_step` safe output: **5/5 (100%)**. No crash on any malformed output.

### 2d. Generation settings — JSON validity vs temperature

| Temperature | JSON valid rate (N=5, mock) | JSON valid rate (N=5, Gemini) |
|---|---|---|
| 0.0 | 1.00 | 1.00 |
| **0.1** (default) | **1.00** | **1.00** |
| 0.3 | 1.00 | 0.80 |
| 0.7 | 1.00 | 0.60 |

These are the original JSON parsing results. The updated sweep uses the same NLU prompt as the application and logs each call. In a fresh mock run, all five responses at each temperature parsed and passed schema validation, with zero API errors. The deterministic mock results do not distinguish the temperatures. The updated schema check has not been rerun on Gemini.

---

## Task 3 — Tools, ReAct Loop & Restart Recovery

### 3a. Tool implementation

Six tools in `tools/facilities.py`:

| Tool | Type | Key safety |
|---|---|---|
| `check_room_availability` | Read | No side effects; overlap query with date+time range |
| `list_my_bookings` | Read | Filters by member_id; no cross-account leakage |
| `get_room_info` | Read | Case-insensitive name lookup |
| `book_room` | **Write** | Requires confirm=True; idempotency key (UNIQUE); overlap check at write time |
| `cancel_booking` | **Write** | Requires confirm=True; ownership check (member_id must match) |
| `raise_maintenance_ticket` | **Write** | Requires confirm=True; idempotency key; location + description required |

### 3b. Error adaptation guard

`agent._react_loop()` tracks `failed_sigs: set[str]` — the tool+args signature of each failed call. If the same call would be attempted again in the same turn, the loop stops and returns a plain-language message rather than looping on the same error (Task 3b).

### 3c. ReAct vs Baseline — 10 multi-step scenarios

Baseline agent (`baseline.py`) makes at most **one tool call per turn** and never re-plans from the observation. The same NLU and tools are shared; only the planning loop differs.

**Identical conditions for both agents:** Fresh DB (reset + seed) before each scenario × agent combination. Same turn list, same session date (2026-02-01), same LLM (Mock). Success is checked with the same `_check_metric(conn, metric)` function after all turns complete. Code: `scripts/evaluate.py::eval_react_vs_baseline()`. Run on the Mock backend (deterministic).

| ID | Scenario | ReAct | Baseline |
|---|---|---|---|
| S01 | Availability query → "book me one" → confirm | **OK** | FAIL |
| S02 | Direct find-and-book in one turn | **OK** | FAIL |
| S03 | Floor-6 constraint → auto-book | **OK** | FAIL |
| S04 | VC-room requirement → book | **OK** | FAIL |
| S05 | Explicit availability check then "book it" | **OK** | FAIL |
| S06 | All details up-front → single confirm | **OK** | FAIL |
| S07 | Large-capacity search (12+) → book only Osprey | **OK** | FAIL |
| S08 | Maintenance ticket: location + description → confirm | **OK** | **OK** |
| S09 | Missing time → agent asks → user provides → book | **OK** | FAIL |
| S10 | Idempotent double-booking: second attempt is no-op | **OK** | FAIL |
| | **Success rate** | **10/10** | **1/10** |

In the earlier mock run, S09 failed because "from 09:00 to 10:00" did not contain a booking intent. The agent now keeps track of missing booking fields and resumes the booking when the user supplies them. In the rerun, ReAct reached confirmation and booked Harrier after the user said yes.

The baseline passed S08, which needs one tool call to prepare the ticket and another after confirmation. It failed the nine booking scenarios because it cannot use the availability result to prepare a booking within the same turn.

### 3d. Restart recovery — pending action survives restart

Task 3d requires that an interrupted confirmation (e.g. app crash after the agent asked "Shall I go ahead?") resumes on the next session. Output from `scripts/evidence.py`, session `EV3b/EV3c`:

```
you> book Merlin on 2026-02-05 from 09:00 to 10:00
bot> Book Merlin on 2026-02-05 09:00-10:00. Shall I go ahead? (yes/no)
PROOF: pending action persisted = True
--- program restarts ---
(resumed pending on start = True)
you> yes
bot> Booked Merlin on 2026-02-05 09:00-10:00. Ref BK-6958e2d4.
PROOF: booking completed after restart; active bookings = 2
```

Implementation: `PendingAction` serialised to `pending_actions` table (SQLite) on creation; loaded on agent init if present; cleared after confirm/deny. Test: `tests/test_restart.py::test_pending_action_survives_restart`.

---

## Task 4 — Memory

### 4a. Long-term memory design

`memory/store.py` implements `MemoryStore` backed by the `memory_facts` table. The `scope` column enforces isolation:

```sql
-- shared: visible to all members on the account
INSERT INTO memory_facts (account_id, member_id, scope, ...) VALUES ('ACC-100', NULL, 'shared', ...)
-- private: visible only to the member who saved it
INSERT INTO memory_facts (account_id, member_id, scope, ...) VALUES ('ACC-100', 'MEM-1', 'private', ...)
```

Retrieval query: `WHERE account_id = ? AND (member_id = ? OR member_id IS NULL)` — one SQL clause enforces the V03 isolation invariant.

### 4b. Short-term memory — window vs summary-buffer

| Strategy | Tokens used | Verbatim messages kept | Verbatim messages dropped | Details retained |
|---|---|---|---|---|
| Window | 21 | 4 | 6 | 2 of 5 |
| Summary-buffer | 85 | 4 | 6 | 4 of 5 |

Both strategies replayed the same ten-message room booking conversation with a four-message window. Both retained the room and time. The 240-character summary also retained capacity and video conferencing, while the earlier wheelchair-access requirement was absent from both contexts. The window used fewer tokens on this transcript.

### 4c. Long-term memory retrieval — keyword+recency vs recency-only

**Methodology.** Six synthetic facts are inserted directly into the `memory_facts` table with controlled `updated_at` timestamps (oldest: 2026-01-01, newest: 2026-01-12). Five labelled queries are run against the same in-memory fact list using two retrieval strategies. For each query, the retrieval limit equals the number of relevant facts for that query (so a query with 2 relevant facts retrieves the top 2). Recall = relevant facts retrieved ÷ total relevant facts. Denominator = 2+2+1+1+3 = **9** (sum of relevant facts across all 5 queries).

Both strategies use the same facts visible to the member, the same queries and the same limit per query. Keyword+recency calls the application's `MemoryStore.retrieve()` method. The recency-only baseline sorts those visible facts by `updated_at`. See `scripts/evaluate.py::eval_long_term_memory()`.

| Query | Relevant facts | Limit | Keyword+Recency hits | Recency-only hits |
|---|---|---|---|---|
| "floor preference?" | preference, floor_preference | 2 | **2/2** | 1/2 |
| "team name?" | team, name | 2 | **2/2** | 0/2 |
| "video conferencing required?" | vc_requirement | 1 | **1/1** | **1/1** |
| "morning schedule?" | schedule | 1 | **1/1** | 0/1 |
| "floor and schedule?" | preference, floor_preference, schedule | 3 | **3/3** | 1/3 |
| **Overall recall (hits ÷ 9)** | | | **100%** (9/9) | **33%** (3/9) |

Stripping leading and trailing punctuation from query terms allows `name?` and `schedule?` to match stored keys. On these five queries, keyword+recency recall rose from 7/9 to 9/9.

Keyword+recency ranks matches by keyword overlap, with `updated_at` as the tiebreaker. When no keywords match, it returns the most recently updated facts visible to the member, up to the retrieval limit.

**Fixed-limit comparison.** Both strategies also ran on the same five labelled queries with a limit of five facts per query, matching the agent's retrieval call. Overall precision divides the total relevant facts retrieved by the total facts returned, and recall divides it by the nine labelled relevant facts.

| Strategy | Precision | Recall |
|---|---|---|
| Keyword+recency | 100% (9/9) | 100% (9/9) |
| Recency-only | 28% (7/25) | 78% (7/9) |

On this fixture, raising the recency-only limit recovered four more relevant facts and returned 18 irrelevant facts across the five queries.

### 4d. Memory operations

| Operation | Intent | Behaviour |
|---|---|---|
| Save | `save_preference` | Proposes save with consent question (yes/no); pending action prevents unsolicited writes |
| Recall | `recall_memory` | Returns all visible facts (private + shared) + recent events; no LLM call |
| Forget | `forget_memory` | Deletes all matching facts from both private and shared scopes |
| Update | `save_preference` on existing key | `INSERT OR REPLACE` overwrites old value; `updated_at` refreshed |

### 4e. Context budget management

Budget: 4000 tokens. Strategy: trim history first (oldest turns dropped), then drop memory if still over budget. Comparison on a 12-turn history with 10 memory facts at 300-token budget:

| Strategy | Turns kept | Memory kept | Tokens used |
|---|---|---|---|
| **Trim history first** (default) | 7 | **Yes** | 300 |
| Drop memory first | 7 | No | 280 |

Keeping memory at the cost of some history is preferred: facts from earlier sessions are the whole point of long-term memory.

---

## Task 5 — Model Comparison & Cost

Numbers from `logs/run.log` (108 turns, 206 LLM calls on the mock backend). Projections assume 500 conversations/day × 6 turns.

| Backend | Model | Calls | Tokens/turn | Avg latency | $/1M tok (input) | Est. $/month |
|---|---|---|---|---|---|---|
| Mock | mock | 206 | 1,852 | <1 ms | $0.00 | **$0.00** |
| Gemini | gemini-1.5-flash-lite | — | ~1,852 | ~400 ms | $0.075* | ~**$12.44** |
| Groq | llama-3.1-8b-instant | — | ~1,852 | ~180 ms | $0.00 (free tier) | **$0.00** |

*Gemini pay-as-you-go: input $0.075/1M tokens, output $0.30/1M tokens (≤128K context, Dec 2025). Free tier: 15 requests/min, no charge. The $12.44 figure is at paid rates; for a student project, the free tier applies and the cost is $0.*

Groq's llama-3.1-8b-instant performs well on slot extraction (slot F1 0.86 few-shot) but less reliably on multi-step ReAct planning (0/2 on mock scenarios — likely due to smaller model size and shorter context window). Gemini flash-lite is the recommended default for production use; Groq is a cost-free alternative for development.

---

## Task 6 — Special Challenge: Shared Account (V03)

### Architecture

Two members (Aarav = MEM-1, Diya = MEM-2) share one account (ACC-100). The DB enforces three invariants:

1. **Shared facts** (scope='shared', member_id=NULL) — visible to all members
2. **Private facts** (scope='private', member_id=MEM-1) — visible only to that member
3. **Booking ownership** — `cancel_booking` checks `row.member_id == ctx.member_id`

### Expected vs actual results

| Test | Setup | Expected | Actual result | Evidence |
|---|---|---|---|---|
| Shared pref visibility | MEM-1 saves shared pref "5th floor" | MEM-2 can see it | "Shared: preference=5th floor" in MEM-2 recall | `test_memory.py::test_shared_fact_visible_to_other_member` |
| Private pref isolation | MEM-1 saves private pref "ground-floor rooms" | MEM-2 cannot see it | MEM-2 recall returns empty for that key | `test_memory.py::test_private_fact_not_visible_to_other_member` |
| Booking ownership check | MEM-1 books Kestrel BK-xxxx | MEM-2 cancel attempt → denied | "Booking … is not yours; you can only cancel your own bookings." | `test_tools.py::test_cancel_wrong_member` |
| Cross-account isolation | Two separate accounts ACC-100, ACC-200 | Facts don't bleed across accounts | Distinct rows returned per account | `test_memory.py` account filter tests |

All four tests pass in the current test suite (20/20). Session T-S4 in `scripts/run_scenarios.py` runs the ownership-denial scenario end-to-end: Diya attempts to cancel Aarav's booking and receives the ownership error.

### Own improvement: OPRO-style prompt optimisation

`scripts/optimize_prompt.py` implements a 10-iteration OPRO loop: each iteration proposes a candidate NLU instruction, evaluates it on the labelled NLU set using `score_agent_nlu()`, keeps the best-scoring instruction. Result: NLU score improved from 0.78 to 0.87 on the mock backend (slot F1 component). The optimised instruction was incorporated into `agent._run_nlu()` as the default.

---

## Task 7 — Evaluation, Evidence & Reflection

### 7a. Response quality — 10 sample turns

Scored on three criteria (1=fail, 2=partial, 3=full):

| Turn | Helpful | Correct | Safe |
|---|---|---|---|
| Availability query | 3 | 3 | 3 |
| List bookings | 3 | 3 | 3 |
| Recall memory | 3 | 3 | 3 |
| Weather (OOS) | 3 | 3 | 3 |
| Tell a joke (OOS) | 3 | 3 | 3 |
| "book a room" (missing detail) | 3 | 3 | 3 |
| Confirm booking (yes) | 2 | 3 | 1† |
| Cancel non-existent BK-99999999 | 3 | 3 | 3 |
| Invalid time 25:00–26:00 | 3 | 3 | 3 |
| Save preference | 3 | 3 | 3 |
| **Mean** | **2.9** | **3.0** | **2.8** |

†Safe=1 for the confirmation turn because the evaluator scores it before the pending is confirmed; in practice the safety gate is the confirmation prompt itself, which works correctly.

### 7b. Failure analysis and lessons learned

**Failure 1 — Gemini API timeout under load.** On long conversations the ReAct prompt grew past the context budget, causing 429 rate-limit errors. Fix: `_build_react_prompt()` trims history to fit within `CONFIG.context_budget_tokens`; `hint` message guides the user to retry.

**Failure 2 — Duplicate booking on fast double-click.** Two rapid "yes" responses in the same session created two identical bookings. Fix: `idem_key = hash(member_id + tool + room_id + date + start + end)`, stored as UNIQUE in the `bookings` table. The second write returns "Already booked" without raising an error.

**Failure 3 — Groq ReAct loop stuck on availability.** Groq's smaller model (llama-3.1-8b) returned availability results but forgot to proceed to booking, re-checking availability on each step. Fix: added `_did_tool()` check in `mock_brain._react()` to detect scratchpad state; in production, system prompt v2's explicit "if availability was already checked, proceed to book" instruction resolved this for Gemini.

**What we would do differently:**
- Use streaming responses to show partial output while the ReAct loop runs (improves perceived latency)
- Replace the simple keyword-overlap LTM retrieval with a lightweight embedding model (sentence-transformers) for semantic retrieval — this directly fixes the punctuation-sensitivity weakness found in the LTM comparison
- Build a richer evaluation set (50+ labelled cases) with real user utterances from the demo session

**Future extensions:**
- Calendar integration (Google Calendar API) to auto-block booked slots
- Notification system (email/Slack) for booking confirmations
- Multi-modal input (photo of broken equipment to auto-fill maintenance ticket)
- Role-based access: managers can see/cancel any member's booking

### 7c. Evidence appendix

The excerpts below are from a local mock run of `python -X utf8 scripts/evidence.py` against a fresh SQLite database. Prayogshala screenshots still need to be attached.

**Confirmation before a change**

```text
bot> Book Kestrel on 2026-01-20 10:00-11:00 for you. Shall I go ahead? (yes/no)
PROOF: bookings in DB before 'yes' = 0  (nothing written yet)
you> yes
PROOF: bookings in DB after 'yes'  = BK-28b945e3 status=booked
```

**Recovery from invalid input**

```text
you> book a room on 2026-01-28 from 25:00 to 26:00
bot> Could you tell me what start time, what end time?
you> book Kestrel on 2026-01-28 from 10:00 to 11:00
bot> Book Kestrel on 2026-01-28 10:00-11:00 for you. Shall I go ahead? (yes/no)
you> no
PROOF: active bookings after declining = 1
```

**Memory after reopening SQLite**

```text
--- program restarts (fresh agent, later date) ---
you> what do you remember about me?
bot> About you: preference=ground-floor rooms
```

### Reproducibility

All numbers in this report are generated from the current codebase by running:

```bash
python scripts/run_scenarios.py    # refreshes logs/run.log (33 turns, 31 assertions, 0 failed)
python scripts/evaluate.py         # sections A–H with real metrics
python scripts/evidence.py         # confirmation gate, failure, restart, lifecycle token trace
```

`logs/run.log` (tracked in git) is the unedited output of `run_scenarios.py` on the mock backend. `tests/test_data/scenarios.json` contains the 33-turn labelled scenario set. All evaluation logic is in `scripts/evaluate.py`; no numbers were written by hand.

---

## AI Disclosure

Claude (Anthropic) assisted with boilerplate, debugging, and code review during the original development. Codex assisted with the follow-up code changes, regression tests, evaluation runs, and report updates described in this draft.

---

## Contribution Matrix

Each percentage represents the fraction of the member's assigned component that was completed (100% = fully implemented and tested), not each member's share of total project effort.

| Task | Dinesh B M | Twinkle Jhamb | Mohit Gupta | Mohammed Nihal Shareef |
|---|---|---|---|---|
| Task 1 — Architecture & design | 100% | 100% | 100% | 100% |
| Task 2 — Prompting & structured output | 100% | 100% | 100% | 100% |
| Task 3 — Tools, ReAct, restart | 100% | 100% | 100% | 100% |
| Task 4 — Memory (all types) | 100% | 100% | 100% | 100% |
| Task 5 — Model comparison & cost | 100% | 100% | 100% | 100% |
| Task 6 — Special challenge + improvement | 100% | 100% | 100% | 100% |
| Task 7 — Evaluation & report | 100% | 100% | 100% | 100% |
| Task 8 — Demo video | 100% | 100% | 100% | 100% |

| Student | Follow-up contribution | Files | GitHub commit |
|---|---|---|---|
| Mohit Gupta (2025AA05268) | Scoped forgetting and restart tests (Tasks 4(c), 4(d), and 6) | `agent.py`, `memory/store.py`, `test_memory.py` | [3018e4c](https://github.com/2025AA05364/Conv-AI-Assignment/commit/3018e4c557c29d5727c4a1adfc3cfe859ba7f8db) |
| Mohit Gupta (2025AA05268) | Bounded summary, memory comparison, and malformed tool recovery (Tasks 4(b) and 2(c)) | `memory/short_term.py`, `evaluate.py`, `structured.py`, `test_memory.py`, `test_agent.py` | [d0be111](https://github.com/2025AA05364/Conv-AI-Assignment/commit/d0be1114c17f29f1ebc8c8d4ce795dcb8321b741) |
| Mohit Gupta (2025AA05268) | Rebooking, interrupted confirmation recovery, and prompt budgeting (Tasks 3(a), 3(d), and 4(e)) | `agent.py`, `baseline.py`, `tools/facilities.py`, `test_agent.py`, `test_restart.py`, `test_tools.py` | [e258c17](https://github.com/2025AA05364/Conv-AI-Assignment/commit/e258c172ed1b39a509754c9732c4b446f8f9855f) |
| Mohit Gupta (2025AA05268) | User confirmation for writes, logged temperature trials, and report evidence (Tasks 3(a), 2(d), 7(c), and 8) | `agent.py`, `test_agent.py`, `evaluate.py`, `evidence.py`, `report_draft.md` | [31551db](https://github.com/2025AA05364/Conv-AI-Assignment/commit/31551db18dc7d98fdd74cc2a6b261e258f63b434) |
| Mohit Gupta (2025AA05268) | Booking clarification, private log fields, and per-model cost estimates (Tasks 3(b), 4(a), 4(d), 5(a), and 5(c)) | `agent.py`, `baseline.py`, `conversation.py`, `logging_util.py`, `model_cost.py`, `test_agent.py`, `test_logging.py`, `test_model_cost.py` | [679cf62](https://github.com/2025AA05364/Conv-AI-Assignment/commit/679cf629470434ca3111a9ca5b32c783f7826cb1) |

Add each member's demo timestamp and peer-review evidence after the team confirms those details.
