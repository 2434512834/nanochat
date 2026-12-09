import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from chat.tool_runtime import builtin_tools, run_tool_turn
from data.sft.prepare_tool_sft import build_record
from nanochat.protocol.tool_calls import parse_tool_result, render_tool_call
from scripts.evaluation import continual_gate
from scripts.evaluation.calibrate_answers import fit_isotonic, read_scores, should_answer
from scripts.prm import freeze_rollouts
from tasks.eval_artifacts import atomic_write_json


def checkpoint(step):
    return {"source": "sft", "model_tag": "fixture", "step": step,
            "checkpoint_sha256": "sha256:" + str(step) * 64}


def test_calibration_requires_and_checks_scoring_identity(tmp_path):
    path = tmp_path / "scores.jsonl"
    row = {"prompt_id": "one", "score": 0.8, "correct": True}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint SHA256"):
        read_scores(path)

    protocol = {"score": "sequence"}
    row.update(checkpoint=checkpoint(1), generation=protocol)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    scores, _, contract = read_scores(path)
    calibration = {**contract, "isotonic_blocks": fit_isotonic(scores.values()), "threshold": 0.9}
    assert should_answer(0.8, calibration, checkpoint=checkpoint(1), generation=protocol)
    with pytest.raises(ValueError, match="does not match"):
        should_answer(0.8, calibration, checkpoint=checkpoint(2), generation=protocol)


def test_tool_time_fixture_and_adapter_timeout():
    tools = builtin_tools(reference_time=datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc))
    assert tools["current_datetime"]("UTC") == "2026-01-02T03:04:00+00:00"
    call = render_tool_call({"id": "1", "name": "slow", "arguments": {}})
    replies = iter((call, "The tool timed out."))

    def timeout():
        raise TimeoutError

    session = SimpleNamespace(
        assistant_end=0,
        get_model_context_tokens=lambda: None,
        render_messages_for_completion=lambda *_args: [1, 2],
        fit_prompt_tokens=lambda *_args, **_kwargs: SimpleNamespace(
            truncated_tokens=0, compressed_tokens=0,
        ),
        generate_messages_reply=lambda *_args, **_kwargs: SimpleNamespace(
            text=next(replies), token_ids=[1],
        ),
    )
    _, transcript = run_tool_turn(session, [{"role": "user", "content": "Check"}], tools={"slow": timeout})
    assert parse_tool_result(transcript[2]["content"]) == {"id": "1", "ok": False, "result": "tool timed out"}


def test_tool_episode_builder_adds_call_result_and_final_answer():
    record = build_record({
        "conversation_id": "add",
        "messages": [{"role": "user", "content": "Add one and two."}],
        "expected_tool_calls": [{"id": "sum", "name": "calculator", "ok": True, "result": 3,
                                 "arguments": {"operation": "add", "left": 1, "right": 2}}],
        "final_answer": "3",
    }, source="fixture")
    assert [message["role"] for message in record["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert parse_tool_result(record["messages"][2]["content"])["result"] == 3
    assert record["messages"][-1]["content"] == "3"


def test_distillation_capture_can_keep_short_original_prompt(monkeypatch):
    original = {"messages": [{"role": "user", "content": "2 + 2?"}]}
    args = SimpleNamespace(examples=1, samples=1, max_new_tokens=2, seed=42)

    def render(conversation, **_kwargs):
        assert conversation is original
        return [1, 2]

    class Task(list):
        def evaluate_detail(self, conversation, completion):
            assert conversation is original
            assert completion == "4"
            return SimpleNamespace(correct=True)

    tokenizer = SimpleNamespace(render_for_completion=render, get_stop_token_ids=lambda: [4],
                                decode=lambda tokens: "4" if tokens == [3] else "")
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=4))
    monkeypatch.setattr(freeze_rollouts, "Engine", lambda *_args: SimpleNamespace(
        generate_batch=lambda *_args, **_kwargs: ([[1, 2, 3, 4]], None),
    ))
    (group,) = freeze_rollouts.capture(Task([original]), model, tokenizer, args,
                                       process_steps=False, add_reasoning_instruction=False)
    assert group["conversation"]["messages"] == original["messages"]
    assert group["candidates"][0]["correct"]


def test_frozen_process_rollout_uses_thinking_prefill(monkeypatch):
    original = {"messages": [{"role": "user", "content": "2 + 2?"}]}
    args = SimpleNamespace(examples=1, samples=1, max_new_tokens=2, seed=42)

    def render(conversation, *, assistant_prefill_mode):
        assert assistant_prefill_mode == "thinking"
        assert "<step>" in conversation["messages"][0]["content"]
        return [1, 2]

    task = type("Task", (list,), {"evaluate_detail": lambda *_: SimpleNamespace(correct=True)})
    tokenizer = SimpleNamespace(
        render_for_completion=render, get_stop_token_ids=lambda: [4],
        decode=lambda tokens: {3: "<step>add</step></think><answer>4</answer>"}[tokens[0]],
    )
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=4))
    monkeypatch.setattr(freeze_rollouts, "Engine", lambda *_: SimpleNamespace(
        generate_batch=lambda *_args, **_kwargs: ([[1, 2, 3, 4]], None),
    ))
    (group,) = freeze_rollouts.capture(task([original]), model, tokenizer, args, process_steps=True)
    assert freeze_rollouts.audit_rollouts([group])["coverage"] == 1.0


def test_gate_keeps_active_checkpoint_when_baseline_is_stale(tmp_path, monkeypatch):
    baseline, candidate, thresholds, decision, active = (
        tmp_path / f"{key}.json" for key in ("baseline", "candidate", "thresholds", "decision", "active")
    )
    common = {"seed": 42, "suite_config": {}, "inference_config": {},
              "eval_suite_fingerprint": "sha256:" + "a" * 64}
    atomic_write_json(baseline, {**common, "resolved_checkpoint": checkpoint(1), "metrics": {"accuracy": 0.5}})
    atomic_write_json(candidate, {**common, "resolved_checkpoint": checkpoint(2), "metrics": {"accuracy": 0.7}})
    atomic_write_json(thresholds, {"accuracy": {"direction": "higher", "max_regression": 0}})
    monkeypatch.setattr(continual_gate, "authenticate_release_checkpoint", lambda reference, _root: (reference, "tokenizer"))
    argv = ["continual_gate", "--baseline", str(baseline), "--candidate", str(candidate),
            "--thresholds", str(thresholds), "--active", str(active)]
    monkeypatch.setattr(sys, "argv", [*argv, "--decision", str(decision)])
    continual_gate.main()
    first = active.read_bytes()

    second_decision = tmp_path / "rejected.json"
    monkeypatch.setattr(sys, "argv", [*argv, "--decision", str(second_decision)])
    with pytest.raises(SystemExit) as error:
        continual_gate.main()
    assert error.value.code == 2
    assert json.loads(second_decision.read_text(encoding="utf-8"))["rejection_reason"] == "stale_baseline"
    assert active.read_bytes() == first
    assert not active.with_name(active.name + ".publish.lock").exists()
