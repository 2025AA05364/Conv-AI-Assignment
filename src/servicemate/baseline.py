"""A deliberately simpler BASELINE agent for the Task 3c comparison.

It uses the same NLU and tools as the real agent, but makes at most ONE tool
call per turn and never feeds the observation back to plan a next step (no
ReAct loop). So a request like "book me a free room at 2pm" — which needs
check-availability THEN book — cannot be completed in one turn, whereas the
ReAct agent chains the two. This isolates the value of the loop itself, holding
the model and tools constant.
"""
from __future__ import annotations

from .agent import Agent
from .structured import NLU


class BaselineAgent(Agent):
    def _react_loop(self, nlu: NLU, user_text: str) -> str:
        s = self.state
        # one-shot: decide a single action from NLU, no observe/replan
        step = self._decide(nlu, scratchpad=[], user_text=user_text)
        self.log.lifecycle(session_id=s.session_id, turn=s.turn, step="baseline.decide",
                           detail={"tool": step.tool})
        if step.ask_user:
            return self._ask_for_details(nlu, step.ask_user)
        if step.final is not None:
            return step.final
        if step.tool is None:
            return "Could you give me a bit more detail?"
        if step.tool.startswith("__"):
            return self._virtual_tool(step, user_text)

        result = self._run_tool(step.tool, step.args)
        if result is None:
            return "Sorry, I can't do that."
        if result.needs_confirmation:
            from .conversation import PendingAction
            from . import pending as pending_store
            s.pending = PendingAction(kind="tool", description=result.confirmation_preview or "this change",
                                          tool=step.tool, args={**step.args, "confirm": True},
                                          payload={"session_date": s.session_date})
            pending_store.save(self.conn, s.account_id, s.member_id, s.pending)
            return f"{result.confirmation_preview} Shall I go ahead? (yes/no)"
        # No second step: if the single tool didn't finish the task, we stop here.
        return result.message
