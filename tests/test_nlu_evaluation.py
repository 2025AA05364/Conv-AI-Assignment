from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import evaluate
from servicemate.structured import NLU


@pytest.mark.parametrize("fewshot", [False, True])
def test_nlu_reports_hard_case_categories_separately(monkeypatch, fewshot):
    predictions = {
        utterance: NLU(intent=intent, entities=slots)
        for utterance, intent, slots, _ in evaluate.NLU_CASES
    }
    predictions["cancel it"] = NLU(intent="unknown")
    agent = SimpleNamespace(_run_nlu=predictions.__getitem__, log=Mock(),
                            state=SimpleNamespace(session_id="test-nlu"))
    make_agent = Mock(return_value=agent)
    monkeypatch.setattr(evaluate, "_nlu_agent", make_agent)

    results = evaluate.eval_nlu(fewshot)

    make_agent.assert_called_once_with(fewshot)
    assert results["hard_cases"] == {
        "missing_details": {"n": 2, "correct": 1, "intent_acc": 0.5},
        "multi_request": {"n": 1, "correct": 1, "intent_acc": 1.0},
    }
    assert results["hard_intent_acc"] == pytest.approx(2 / 3)
    assert results["intent_acc"] == pytest.approx(14 / 15)
    assert results["slot_f1"] == 1.0
    agent.log.event.assert_called_once_with("nlu_eval", session_id="test-nlu", fewshot=fewshot, **results)
