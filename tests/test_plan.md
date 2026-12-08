# Test Plan (Section 6)

Fixed for the final runs. Data: `tests/test_data/scenarios.json` (replayed by
`scripts/run_scenarios.py`) + unit/integration tests in `tests/`.

## Why this gives good coverage
The brief requires specific categories. Each is exercised at least once; the
returning-customer thread spans **three+ sessions on different dates** with a
changed fact, a forget request, and past events. Counts below are user turns.

| Required category | Where | Count |
|---|---|---|
| Missing details | `missing_detail`, `book a room` (no date/time) | 1+ |
| More than one ask | `multi_ask` ("book … and tell me my bookings") | 1 |
| Out-of-scope | `out_of_scope` (weather, leave balance, joke) | 3 |
| Multi-step (with end state) | `multi_step` (availability→book→confirm) | 1+ |
| Refused by business rule | `ownership_rule` (cancel a booking not yours / not found) | 1 |
| Returning customer, ≥3 sessions, different dates | T-S1 (01-12) → T-S2 (01-19) → T-S5 (01-25) | 3 sessions |
| Fact that changes | `change_fact` → `recall_after_change` | 1 |
| Forget request | `forget` → `recall_after_forget` | 1 |
| Important past event | booking/ticket recorded in `memory_events`, shown in recall | ✓ |
| Privacy isolation (V03) | `privacy_isolation` (Diya can't see Aarav's private fact) | 1 |
| Idempotency edge case | `idempotency` (duplicate confirmed booking) | 1 |
| Bad input | `bad_input` (invalid time) | 1 |

Total user turns ≥ 30 across 7 sessions (see runner summary: "Turns run").

## Expected end states (multi-step)
- T-S1 book: one `bookings` row, status `booked`, for MEM-1.
- T-S7 duplicate: still exactly **one** row for that slot (idempotency).
- T-S5 ticket: one `tickets` row, status `open`.
- T-S5 forget: zero `memory_facts` rows with key `preference` for MEM-1.

## How numbers are produced
Every LLM/tool call is logged to `logs/run.log` (JSONL). Token counts come from
`tokens.count_tokens` (method printed by `tokens.method()`), latency from the
client. Report figures are computed from this log, not re-estimated.

## Run
```bash
python scripts/run_scenarios.py      # transcript + coverage + assertions; writes the log
python -m pytest -q                  # 20 unit/integration checks
```
