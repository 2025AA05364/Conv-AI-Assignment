# ServiceMate — Architecture (Task 1b)

## Component diagram

```
                 ┌──────────────────────────────────────────────────────────┐
                 │                        USER (CLI)                          │
                 │                      app.py : main()                       │
                 └───────────────────────────┬──────────────────────────────┘
                                             │ user text
                                             ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │              CONVERSATION MANAGER / AGENT                  │
                 │                   agent.py : Agent.handle_turn             │
                 │                                                            │
                 │  understand ─► plan ─► act ─► observe ─► respond (ReAct)   │
                 └───┬───────────────┬───────────────┬───────────────┬───────┘
                     │               │               │               │
         NLU + plan  │        tool   │       memory  │      budgeted  │ logging
                     ▼               ▼               ▼               ▼
        ┌──────────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │       LLM         │ │    TOOLS     │ │   MEMORY     │ │   LOGGER     │
        │ llm.py            │ │ tools/       │ │ memory/      │ │ logging_util │
        │  OllamaLLM        │ │  base.py     │ │  store.py    │ │  run.log     │
        │  MockLLM          │ │  facilities  │ │  short_term  │ │  (JSONL,     │
        │ (mock_brain.py)   │ │  (6 tools)   │ │              │ │   redacted)  │
        └──────────────────┘ └──────┬───────┘ └──────┬───────┘ └──────────────┘
                                    │                │
             structured.py         ▼                ▼
             (parse/validate   ┌─────────────────────────────────┐
              /recover)        │        SQLite  (db/)            │
                               │ accounts·members·rooms·bookings │
        conversation.py        │ tickets·memory_facts·events     │
        (ConversationState     └─────────────────────────────────┘
         kept OUTSIDE the LLM)
```

## Request lifecycle (Task 1d)
`understand` → NLU call (`agent._run_nlu`, `structured.validate_nlu`) merges
entities into `ConversationState.slots`.
`plan` → `agent._decide` builds a budgeted prompt (`_build_react_prompt`) and
asks the LLM for a `Step` (`structured.validate_step`).
`act` → `agent._run_tool` executes a validated tool; a write needing
confirmation stops the loop and asks the user.
`observe` → the tool result is appended to the per-turn scratchpad.
`respond` → `final` reply, `ask_user` question, or confirmation request.

## Orchestration patterns (Task 1c)
- **No agent needed** (direct call): "what are my bookings?", "what do you
  remember about me?" → a single tool / memory read, no planning.
- **Workflow** (fixed steps): raise a maintenance ticket → collect location +
  description → confirm → write.
- **Router**: intent classification in NLU routes to the right handler.
- **Agent / ReAct** (dynamic, multi-step): "book me a free room at 2pm" →
  check availability → pick a room → book → confirm.

## Key choices and rejected alternatives
- **State outside the LLM** (chosen) vs. stuffing all history into the prompt
  (rejected: unbounded tokens, no reliable slot tracking, challenge V03 needs a
  queryable scope model).
- **Explicit confirmation + idempotency key** (chosen) vs. trusting the model
  to ask (rejected: models forget; duplicates and phantom bookings are the exact
  complaints in the brief).
- **Swappable LLM with a deterministic mock** (chosen) vs. a single hosted model
  (rejected: not reproducible offline, no local-LLM requirement met, harder to
  test and to compare models for Task 5).
- **SQLite** (chosen) vs. in-memory dict (rejected: memory must survive a
  program restart).

## Shared-account model (V03)
`memory_facts(scope, member_id)`: `scope='shared'` rows have `member_id=NULL`
and are visible to everyone on the account; `scope='private'` rows are visible
only to their member. `bookings`/`tickets` carry `member_id` for ownership
checks. `MemoryStore.visible_facts()` enforces the split; the other member's
private facts are never selected.
