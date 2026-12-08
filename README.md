# ServiceMate — Office Facilities Desk Assistant (Variant V03)

A tool-using conversational agent with memory, for an **office facilities help desk**.
It understands a request, calls real tools against a database (with confirmation
before any change), runs a ReAct loop for multi-step tasks, and remembers
customers across sessions — with the **V03 shared-account** split between shared
and private facts.

> Conversational AI (AIMLCZG521) — Group Assignment 1. Group 110, Variant V03
> (Office facilities desk + Special challenge #3: Shared family/team account).

## What it does
- **Check** room availability; **book**/**cancel** rooms; **raise** maintenance tickets.
- **Understand** requests, extract details (date/time/room/capacity), and ask when a detail is missing.
- **Act** only through validated tools; **confirm before any change**; never fabricate a result.
- **Remember** across sessions: private preferences per member, shared facts per account, episodic events.
- **Shared account (V03):** two people share one account; one member never sees the other's private facts.

## Requirements
- Python 3.11+ (developed on 3.14). Core runtime is **standard library only**.
- Optional: `pytest` (tests), a local **Ollama** server for a real LLM.

## Setup

### On BITS Prayogshala (JupyterLab)
1. Open **JupyterLab → File → New → Terminal**
2. Clone the repo and install dependencies:
```bash
git clone https://github.com/2025AA05364/Conv-AI-Assignment.git
cd Conv-AI-Assignment
pip install -r requirements.txt
cp .env.example .env
```
3. Open **`demo.ipynb`** in JupyterLab and run all cells — it covers all Task 7(c)
   evidence scenarios, evaluation metrics and the full test suite.
   Screenshots from this notebook serve as the required Prayogshala evidence.

### Local setup
```bash
cd servicemate
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                        # adjust if using Ollama
```

### Backends
- **mock** (default, no model needed): a deterministic rule-based brain so the
  whole system runs offline and tests are reproducible.
- **ollama** (real LLM): install [Ollama](https://ollama.com), pull the models,
  then set `SERVICEMATE_LLM=ollama` in `.env` (or pass `--backend ollama`):
  ```bash
  ollama pull llama3.1:8b          # primary model (OLLAMA_MODEL)
  ollama pull qwen2.5:7b           # alt model for Task 5 comparison (OLLAMA_MODEL_ALT)
  ollama serve                     # start the Ollama server (keep running)
  ```
  The `.env` defaults already reference these identifiers; change them to any
  model you have pulled.

## Run

### Browser chat UI (recommended for demos)
```bash
python -m servicemate --web                 # opens at http://localhost:8000
python -m servicemate --web --port 8080     # custom port
```
The UI lets you pick a member (Aarav / Diya), set the session date, and chat. Use it
to capture screenshots for the report appendix.

### CLI chat
```bash
# Aarav = MEM-1, Diya = MEM-2, both share account ACC-100
python -m servicemate --member MEM-1 --date 2026-01-12
python -m servicemate --member MEM-2 --date 2026-01-20 --backend ollama

# switch system prompt version (Task 2a comparison)
python -m servicemate --member MEM-1 --date 2026-01-12 --prompt v1
python -m servicemate --member MEM-1 --date 2026-01-12 --prompt v2   # default

python -m servicemate --reset               # reset + reseed synthetic DB
```

## Reproduce the evaluation
```bash
# replay all 30+ test scenarios end-to-end; writes logs/run.log
python scripts/run_scenarios.py
SERVICEMATE_LLM=ollama python scripts/run_scenarios.py   # with a real model

# unit + integration tests (Tasks 3 & 4 evidence)
python -m pytest -q

# comparison numbers for the report:
python scripts/evaluate.py        # NLU metrics, ReAct-vs-baseline, memory, budget (Tasks 2b,3c,4b,4e)
python scripts/model_cost.py --price gpt-4o-mini=0.60   # per-model tokens + monthly cost from the log (Task 5)
python scripts/optimize_prompt.py --iters 4             # OPRO/GEPA-style prompt optimizer (Task 6 own improvement)
python scripts/evidence.py        # the 3 required appendix scenarios (Task 7c)
```
Every LLM and tool call is appended to `logs/run.log` (JSONL). All report
numbers must be computed from that file.

## Layout
```
src/servicemate/
  app.py            session factory + interactive CLI
  agent.py          ReAct loop: understand -> plan -> act -> observe -> respond
  conversation.py   conversation state (kept outside the LLM)
  structured.py     NLU/step schemas, JSON parsing, validation, recovery
  llm.py            LLM clients: OllamaLLM + MockLLM
  mock_brain.py     deterministic rule-based stand-in for the mock backend
  tokens.py         token counting (tiktoken if present, else heuristic)
  logging_util.py   JSONL logger with privacy redaction
  prompts/          system_prompt_v1.txt, system_prompt_v2.txt (Task 2a)
  tools/            base framework + facilities tools (Task 3)
  memory/           store.py (long-term, shared/private), short_term.py (Task 4)
  db/               SQLite schema + synthetic seed
scripts/run_scenarios.py   scenario replay / evaluation harness
tests/              unit + integration tests, tests/test_data/scenarios.json
docs/               architecture + report outline
```

## Key design choices (see docs/architecture.md)
- **State outside the LLM**: the model is stateless per call; `ConversationState`
  holds slots, pending confirmations and short-term memory.
- **Confirmation + idempotency**: writes refuse to run without `confirm=True`;
  an `idem_key` UNIQUE constraint stops duplicate changes.
- **Shared/private memory**: `memory_facts.scope` + nullable `member_id`.
- **Swappable LLM**: identical agent code path for mock and Ollama, so behaviour
  is testable offline and comparable across models (Task 5).

## Synthetic data only
All customers, rooms and bookings are made up. No real personal data. Personal
free-text is redacted before it reaches the log.

## Tested on
Python 3.11 – 3.14. Core runtime: **standard library only** (sqlite3, urllib,
json, argparse, http.server). Tests require `pytest>=8.0`; token counting uses a
built-in heuristic unless `tiktoken` is also installed. Developed and tested on
BITS Prayogshala (Linux VM) and macOS.
