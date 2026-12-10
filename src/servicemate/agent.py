"""The ServiceMate agent: understand -> plan -> act -> observe -> respond.

Per user turn:
  1. If a write is awaiting confirmation, interpret yes/no first (never re-plan
     a confirmed action — just execute it, which keeps writes idempotent).
  2. Understand: one structured NLU call; merge entities into conversation slots.
  3. Handle memory intents (recall / save-with-consent / forget) directly.
  4. ReAct loop: ask the model for the next Step; run the tool; observe; repeat
     until the model asks the user, finalises, or a write needs confirmation,
     or the step budget is hit.
Every LLM and tool call is logged; replies never assert un-run actions.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .config import CONFIG
from .conversation import ConversationState, PendingAction
from .llm import BaseLLM, get_llm
from .logging_util import RunLogger
from .memory.store import MemoryStore
from . import pending as pending_store
from .structured import (NLU, Step, parse_json, recover_step, validate_nlu,
                         validate_step)
from .tokens import count_tokens
from .tools import all_tools, get_tool
from .tools.base import ToolContext, ToolError

PROMPT_DIR = Path(__file__).parent / "prompts"
MAX_REACT_STEPS = 5
_AFFIRM = re.compile(r"\b(yes|yep|yeah|sure|ok|okay|confirm|go ahead|do it|please do|correct)\b", re.I)
_DENY = re.compile(r"\b(no|nope|don't|dont|cancel that|stop|never mind|nevermind)\b", re.I)


def load_system_prompt(version: str = "v2") -> str:
    return (PROMPT_DIR / f"system_prompt_{version}.txt").read_text(encoding="utf-8").strip()


class Agent:
    def __init__(self, state: ConversationState, conn, *, llm: BaseLLM | None = None,
                 logger: RunLogger | None = None, prompt_version: str = "v2"):
        self.state = state
        self.conn = conn
        self.llm = llm or get_llm()
        self.log = logger or RunLogger()
        self.system_prompt = load_system_prompt(prompt_version)
        self.mem = MemoryStore(conn, state.account_id, state.member_id)
        self.tool_names = {t.name for t in all_tools()}
        # Resume an in-flight confirmation left by a previous (possibly crashed)
        # session for this member — Task 3d restart-continue.
        if state.pending is None:
            restored = pending_store.load(conn, state.account_id, state.member_id)
            if restored is not None:
                state.pending = restored
                self.log.lifecycle(session_id=state.session_id, turn=0,
                                   step="restart.resume_pending",
                                   detail={"kind": restored.kind})

    # -- public -------------------------------------------------------------
    def handle_turn(self, user_text: str) -> str:
        s = self.state
        s.turn += 1
        s.short_term.add("user", user_text)
        self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="understand.input",
                            detail={"len": len(user_text)})

        # 1) pending confirmation takes priority
        if s.pending is not None:
            reply = self._resolve_pending(user_text)
            if reply is not None:
                s.short_term.add("assistant", reply)
                return reply

        # 2) understand
        previous_room = s.slots.get("room")
        nlu = self._run_nlu(user_text)
        if s.booking_missing:
            if (nlu.intent == "unknown" and not nlu.out_of_scope
                    and any(nlu.entities.get(field) for field in s.booking_missing)):
                nlu.intent = "book_room"
                nlu.requires_confirmation = True
            if (nlu.intent != "book_room" or nlu.out_of_scope
                    or (previous_room and nlu.entities.get("room", previous_room) != previous_room)):
                s.clear_task_slots()
                s.merge_slots(nlu.entities)
            s.booking_missing = ()
        self._fill_domain_slots(nlu, user_text)

        # 3) memory intents handled directly
        if nlu.intent == "recall_memory":
            reply = self.mem.recall_text()
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="memory.recall", detail={})
            s.short_term.add("assistant", reply)
            return reply
        if nlu.intent == "save_preference":
            reply = self._propose_save_pref(user_text)
            s.short_term.add("assistant", reply)
            return reply
        if nlu.intent == "forget_memory":
            reply = self._do_forget(user_text)
            s.short_term.add("assistant", reply)
            return reply

        # 4) ReAct loop
        reply = self._react_loop(nlu, user_text)
        s.short_term.add("assistant", reply)
        return reply

    # -- understand ---------------------------------------------------------
    def _nlu_messages(self, user_text: str) -> list[dict]:
        s = self.state
        lead = getattr(self, "nlu_instruction", None) or (
            "Extract the user's request as JSON with keys: intent, entities, "
            "missing, out_of_scope, requires_confirmation.")
        sys = (lead + "\n"
               f"SESSION_DATE: {s.session_date}\n"
               "Valid intents: check_availability, book_room, cancel_booking, "
               "raise_ticket, list_bookings, room_info, recall_memory, "
               "forget_memory, save_preference, smalltalk, out_of_scope.\n"
               "Dates as YYYY-MM-DD, times as HH:MM 24h.")
        if getattr(self, "nlu_fewshot", False):
            sys += (
                '\nExamples:\n'
                'User: "any room free tomorrow 2pm-3pm for 4?" -> '
                '{"intent":"check_availability","entities":{"start":"14:00","end":"15:00","capacity":4},'
                '"missing":[],"out_of_scope":false,"requires_confirmation":false}\n'
                'User: "book a room" -> '
                '{"intent":"book_room","entities":{},"missing":["date","start","end"],'
                '"out_of_scope":false,"requires_confirmation":true}')
        return [{"role": "system", "content": sys}, {"role": "user", "content": user_text}]

    def _run_nlu(self, user_text: str) -> NLU:
        s = self.state
        resp = self._call_llm(self._nlu_messages(user_text), purpose="nlu")
        if not resp.ok:
            detail = resp.raw.get("detail") or resp.raw.get("error") or "API error"
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="understand.llm_error",
                               detail={"error": detail})
            return NLU(intent="unknown")
        try:
            obj = parse_json(resp.text)
            nlu, errs = validate_nlu(obj)
        except Exception as e:
            nlu, errs = NLU(intent="unknown"), [str(e)]
        if errs:
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="understand.validate",
                               detail={"errors": errs})
        self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="understand.nlu",
                           detail={"intent": nlu.intent, "missing": nlu.missing})
        s.merge_slots(nlu.entities)
        return nlu

    def _fill_domain_slots(self, nlu: NLU, user_text: str) -> None:
        """Domain heuristics that depend on the raw utterance (ticket location/
        description, preference value). Kept here, not in the generic NLU."""
        s = self.state
        if nlu.intent == "raise_ticket":
            if "room" in s.slots and "location" not in s.slots:
                s.slots["location"] = s.slots["room"]
            m = re.search(r"in (?:the )?([A-Z][a-z]+|floor \d+|room \w+)", user_text)
            if m and "location" not in s.slots:
                s.slots["location"] = m.group(1)
            if "description" not in s.slots and len(user_text) >= 8:
                s.slots["description"] = user_text.strip()

    # -- ReAct --------------------------------------------------------------
    def _react_loop(self, nlu: NLU, user_text: str) -> str:
        s = self.state
        scratchpad: list[dict] = []
        free_rooms: list[dict] = []
        failed_sigs: set[str] = set()
        for step_i in range(1, MAX_REACT_STEPS + 1):
            step = self._decide(nlu, scratchpad, user_text)
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="plan.think",
                               detail={"i": step_i, "tool": step.tool})
            if step.ask_user:
                return self._ask_for_details(nlu, step.ask_user)
            if step.final is not None:
                return step.final
            if step.tool is None:
                return "Could you give me a bit more detail?"

            # virtual memory tools can appear mid-plan
            if step.tool.startswith("__"):
                return self._virtual_tool(step, user_text)

            # Adapt, don't repeat: if this exact call already failed this turn,
            # stop rather than loop on the same error (Task 3b).
            sig = f"{step.tool}:{sorted(step.args.items())}"
            if sig in failed_sigs:
                self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="plan.stop",
                                   detail={"reason": "repeat_failed_call", "tool": step.tool})
                last = scratchpad[-1]["message"] if scratchpad else "I couldn't complete that."
                return f"{last} I won't retry the same step — could you adjust the details?"

            result = self._run_tool(step.tool, step.args)
            if result is None:
                scratchpad.append({"tool": step.tool, "ok": False, "message": "unknown tool"})
                failed_sigs.add(sig)
                continue

            # write needing confirmation -> stop and ask the user
            if result.needs_confirmation:
                s.pending = PendingAction(kind="tool", description=result.confirmation_preview or "this change",
                                          tool=step.tool, args={**step.args, "confirm": True},
                                          payload={"session_date": s.session_date})
                pending_store.save(self.conn, s.account_id, s.member_id, s.pending)
                return f"{result.confirmation_preview} Shall I go ahead? (yes/no)"

            obs = {"tool": step.tool, "ok": result.ok, "message": result.message, "data": result.data}
            scratchpad.append(obs)
            if not result.ok:
                failed_sigs.add(sig)
            if step.tool == "check_room_availability" and result.ok:
                free_rooms = result.data or []
        # step budget exhausted
        self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="plan.stop",
                           detail={"reason": "max_steps"})
        last = scratchpad[-1]["message"] if scratchpad else "I couldn't complete that in time."
        return last

    def _ask_for_details(self, nlu: NLU, question: str) -> str:
        if nlu.intent == "book_room" and not nlu.out_of_scope:
            self.state.booking_missing = tuple(
                field for field in ("date", "start", "end") if not self.state.slots.get(field)
            )
        return question

    def _decide(self, nlu: NLU, scratchpad: list[dict], user_text: str) -> Step:
        s = self.state
        state_blob = {
            "nlu": nlu.to_dict(),
            "slots": s.slots,
            "scratchpad": scratchpad,
            "raw_user": user_text,
            "session_date": s.session_date,
        }
        messages, breakdown = self._build_react_prompt(state_blob)
        self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="budget", detail=breakdown)
        if breakdown["total"] > breakdown["budget"]:
            return Step(ask_user="Could you shorten your request or split it into smaller steps?")
        resp = self._call_llm(messages, purpose="react")
        if not resp.ok:
            detail = resp.raw.get("detail") or resp.raw.get("error") or "API error"
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="plan.llm_error",
                               detail={"error": detail})
            hint = ("Please try again." if "timed out" in str(detail).lower()
                    else "Please check your API key in the sidebar.")
            return Step(final=f"Service error: {detail}. {hint}")
        try:
            obj = parse_json(resp.text)
            step, errs = validate_step(obj, self.tool_names | {"__recall__", "__save_pref__", "__forget__"})
            if errs:
                self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="plan.validate",
                                   detail={"errors": errs})
                if step is None or (step.tool is None and not step.is_terminal):
                    step = recover_step(obj)
        except Exception as e:
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="plan.parse_error",
                               detail={"error": str(e)})
            step = Step(final="Sorry, I had trouble there. Could you rephrase?")
        return step

    def _build_react_prompt(self, state_blob: dict):
        """Assemble the prompt within the context budget (Task 4e) and return a
        per-section token breakdown for the log."""
        s = self.state
        sys = self.system_prompt
        catalog = "Available tools:\n" + "\n".join(t.schema_line() for t in all_tools())
        instruct = ('Decide the next step. Respond with ONLY a JSON object: '
                    '{"thought": str, "tool": str|null, "args": object, '
                    '"ask_user": str|null, "final": str|null}. '
                    'Use a tool to act, ask_user for a missing detail or confirmation, '
                    'or final for the reply. Never claim an unconfirmed result.')
        mem_facts = self.mem.retrieve(state_blob.get("raw_user", ""), limit=5)
        mem_text = "Known facts: " + "; ".join(f"{f['key']}={f['value']}" for f in mem_facts) if mem_facts else ""
        history = s.short_term.render()

        budget = CONFIG.context_budget_tokens - CONFIG.reply_reserve_tokens
        sections = {
            "system": sys, "tools": catalog, "memory": mem_text,
            "instruction": instruct, "state": json.dumps(state_blob),
        }
        tok = {k: count_tokens(v) for k, v in sections.items()}
        hist_tokens = sum(count_tokens(h["content"]) for h in history)
        # Trim history first if over budget.
        while history and (sum(tok.values()) + hist_tokens) > budget:
            dropped = history.pop(0)
            hist_tokens -= count_tokens(dropped["content"])
        if mem_text and (sum(tok.values()) + hist_tokens) > budget:
            sections["memory"] = ""
            tok["memory"] = 0

        messages = [{"role": "system", "content": sections["system"]},
                    {"role": "system", "content": sections["tools"]}]
        if sections["memory"]:
            messages.append({"role": "system", "content": sections["memory"]})
        messages += history
        messages.append({"role": "system", "content": sections["instruction"]})
        messages.append({"role": "user", "content": sections["state"]})
        breakdown = {**tok, "history": hist_tokens,
                     "total": sum(tok.values()) + hist_tokens, "budget": budget}
        return messages, breakdown

    # -- tools --------------------------------------------------------------
    def _tool_ctx(self, session_date: str | None = None) -> ToolContext:
        s = self.state
        return ToolContext(conn=self.conn, account_id=s.account_id, member_id=s.member_id,
                           session_date=session_date or s.session_date, session_id=s.session_id)

    def _run_tool(self, name: str, args: dict, attempt: int = 1, *,
                  session_date: str | None = None, confirmed: bool = False):
        tool = get_tool(name)
        if tool is None:
            return None
        if tool.is_write:
            args = {**args, "confirm": confirmed}
        s = self.state
        t0 = time.perf_counter()
        try:
            result = tool.func(self._tool_ctx(session_date), args)
        except ToolError as e:
            from .tools.base import ToolResult
            result = ToolResult(ok=False, message=f"Input problem: {e}")
        except Exception as e:  # unexpected — never fabricate success
            from .tools.base import ToolResult
            result = ToolResult(ok=False, message=f"Tool error: {e}")
        latency = (time.perf_counter() - t0) * 1000
        self.log.tool_call(session_id=s.session_id, turn=s.turn, tool=name, args=args,
                           ok=result.ok, needs_confirmation=result.needs_confirmation,
                           latency_ms=latency, attempt=attempt)
        return result

    # -- confirmation -------------------------------------------------------
    def _resolve_pending(self, user_text: str) -> str | None:
        s = self.state
        pending = s.pending
        if _DENY.search(user_text) and not _AFFIRM.search(user_text):
            s.pending = None
            pending_store.clear(self.conn, s.account_id, s.member_id)
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="confirm.deny", detail={})
            return "No problem, I won't do that. Anything else?"
        if _AFFIRM.search(user_text):
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="confirm.yes",
                               detail={"kind": pending.kind})
            if pending.kind == "save_pref":
                res = self.mem.save_fact(pending.payload["key"], pending.payload["value"],
                                         scope=pending.payload["scope"], source="user")
                reply = f"Got it — I'll remember that ({res['action']})."
            else:
                result = self._run_tool(pending.tool, pending.args,
                                        session_date=pending.payload.get("session_date"), confirmed=True)
                if result and result.ok:
                    reply = result.message
                else:
                    reply = (result.message if result else "That didn't go through.") + " Nothing was changed."
            pending_store.clear(self.conn, s.account_id, s.member_id)
            s.pending = None
            s.clear_task_slots()
            return reply
        # ambiguous — ask again
        return f"Just to confirm: {pending.description} (yes/no)"

    # -- memory intents -----------------------------------------------------
    def _propose_save_pref(self, user_text: str) -> str:
        s = self.state
        value = re.sub(
            r"^(please remember (our|that|my)|remember (our|that|my)|i prefer|"
            r"note that i|please note|note that|our)\s*",
            "", user_text.strip(), flags=re.I).strip(" .")
        shared = bool(re.search(r"\bour\b|shared|everyone|address|office", user_text, re.I))
        scope = "shared" if shared else "private"
        key = "office" if re.search(r"office|address", user_text, re.I) else "preference"
        s.pending = PendingAction(kind="save_pref",
                                  description=f"remember {'(shared) ' if shared else ''}\"{value}\"",
                                  payload={"key": key, "value": value, "scope": scope})
        pending_store.save(self.conn, s.account_id, s.member_id, s.pending)
        return f'You said: "{value}". Shall I save this {"for the whole account" if shared else "for you"}? (yes/no)'

    def _do_forget(self, user_text: str) -> str:
        """Forget only facts the current member is entitled to remove.

        In a V03 shared account, "my preference" means the requester's private
        preference; it must not erase an account-wide fact with the same key.
        Shared facts are targeted only when the user explicitly says "our",
        "shared", "team", or "account". An unqualified request defaults to
        the requester's private memory as the safer interpretation.
        """
        s = self.state
        raw_term = re.sub(r"^.*\bforget\b\s*", "", user_text, flags=re.I).strip(" .?")
        shared_request = bool(re.search(r"\b(our|shared|team|account)\b", raw_term, re.I))
        explicit_private = bool(re.search(r"\b(my|mine|personal)\b", raw_term, re.I))
        term = re.sub(r"^(my|mine|our|shared|team|account|that|about|personal)\s+", "", raw_term,
                      flags=re.I).strip()
        facts = self.mem.visible_facts()
        # A value-specific request can safely target the scope of that value.
        # A key-only request such as "forget preference" is ambiguous when the
        # same key exists in both scopes, so it defaults to private memory.
        value_matches = [f for f in facts if term and term.lower() in f["value"].lower()]
        key_matches = [f for f in facts if term and term.lower() in f["key"].lower()]
        if shared_request:
            target_scope = "shared"
        elif explicit_private:
            target_scope = "private"
        elif len(value_matches) == 1 and not key_matches:
            target_scope = value_matches[0]["scope"]
        else:
            target_scope = "private"
        removed = 0
        for fact in facts:
            matches = term and (
                term.lower() in fact["key"].lower()
                or term.lower() in fact["value"].lower()
            )
            if matches and fact["scope"] == target_scope:
                removed += self.mem.forget(fact["key"], scope=target_scope)
        self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="memory.forget",
                           detail={"removed": removed, "scope": target_scope})
        if removed:
            return f"Done — I've forgotten that. ({removed} item(s) removed from {target_scope} memory.)"
        return "I didn't find anything matching that in your " + target_scope + " memory."

    def _virtual_tool(self, step: Step, user_text: str) -> str:
        if step.tool == "__recall__":
            return self.mem.recall_text()
        if step.tool == "__forget__":
            return self._do_forget(user_text)
        if step.tool == "__save_pref__":
            return self._propose_save_pref(user_text)
        return "Okay."

    # -- llm wrapper --------------------------------------------------------
    def _call_llm(self, messages, *, purpose: str, temperature: float | None = None):
        s = self.state
        temperature = CONFIG.temperature if temperature is None else temperature
        resp = self.llm.chat(messages, temperature=temperature, purpose=purpose)
        self.log.llm_call(session_id=s.session_id, turn=s.turn, model=resp.model, purpose=purpose,
                          prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                          latency_ms=resp.latency_ms, temperature=temperature, ok=resp.ok)
        if not resp.ok:
            self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="llm.error",
                               detail={"model": resp.model})
        return resp
