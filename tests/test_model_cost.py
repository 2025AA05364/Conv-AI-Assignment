import json

from scripts.model_cost import aggregate, main


def test_cost_uses_distinct_turns_for_each_model(tmp_path, capsys):
    log = tmp_path / "models.jsonl"
    calls = [("a", 1, 100), ("a", 1, 50), ("b", 1, 200), ("b", 2, 400)]
    records = [
        {"kind": "llm_call", "model": model, "session_id": model, "turn": turn,
         "prompt_tokens": tokens, "completion_tokens": 0}
        for model, turn, tokens in calls
    ]
    log.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    by_model, distinct_turns = aggregate(log)
    assert distinct_turns == 3
    assert by_model["a"]["turns"] == 1
    assert by_model["b"]["turns"] == 2

    assert main(["--log", str(log), "--price", "a=1000", "--price", "b=1000",
                 "--conversations-per-day", "1", "--turns-per-conversation", "1"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["a", "2", "150.0", "0.0", "1000.00", "4.50"] in rows
    assert ["b", "2", "300.0", "0.0", "1000.00", "9.00"] in rows
