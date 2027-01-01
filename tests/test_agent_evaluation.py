"""Framework, split isolation and actual Dense generation are distinct assertions."""
from copy import deepcopy
import hashlib
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nanochat.agent.evaluation import evaluate, run_episode, update_report
from nanochat.agent.inference import GenerationLimit, ModelResponder, report_file
from nanochat.agent.json_decoding import ObjectDecoder, json_prefix
from nanochat.agent.protocol import TOOL_ACTION_FORMAT, public_prompt, serialize
from scripts import agent_eval
from scripts.agent_chat import environment


def _side(value, *, stable=False):
    answer = "公开" if stable else str(value)
    step = {"tool": "read", "arguments": {"path": "记录"}}
    goal = {"answer": answer, "constraints": {"steps": [step]}}
    env = dict(protocol_version=2, interactive=True, max_steps=3, tools=["list", "read"], goal=goal,
               files={"记录": f"{answer}\n附注 {value}"})
    question = public_prompt(env, "给出文件记录第一行的值。")
    actions = [dict(tool="read", path="记录"), dict(tool="finish", answer=answer)]
    meta = dict(sample_id=f"item-{value}", split="dev", evaluation_slice="COUNTERFACTUAL",
                kind="tool", task_family="file", difficulty=1, counterfactual_group="pair")
    return dict(prompt=question, answer=serialize(actions), environment=env, verifier="agent",
                split="dev", agent_metadata=meta)


def test_counterfactual_both_correct_and_insensitive_to_irrelevant_change():
    for stable in (False, True):
        rows = [_side(23, stable=stable), _side(71, stable=stable)]
        trace = []
        report = evaluate(rows, "replay", save=trace.append)
        assert report["metrics"]["counterfactual_pair_accuracy"]["value"] == 1
        assert report["metrics"]["no_tool_accuracy"]["value"] is None
        assert report["metrics"]["generated_tokens_per_success"]["value"] is None
        assert report["pairs"][0]["observations_changed"]
        assert report["pairs"][0]["answer_changed"] is not stable
        assert trace[0]["trace"][0]["event"]["episode_id"] != trace[1]["trace"][0]["event"]["episode_id"]
    # The first answer is valid only on the first side.
    rows = [_side(23), _side(71)]
    report = evaluate(rows, "scripted", script=json.loads(rows[0]["answer"]))
    assert report["passed"] == 1
    assert report["metrics"]["counterfactual_pair_accuracy"]["value"] == 0
    rows[0]["answer"], rows[1]["answer"] = rows[1]["answer"], rows[0]["answer"]
    assert evaluate(rows, "replay")["passed"] == 0


def test_five_worlds_do_not_inflate_pair_metrics():
    from data.agent_zh.generation import groups
    rows = next(groups(dict(sample_count=12)))
    result = evaluate(rows, "replay")
    assert result["metrics"]["stock_five_accuracy"]["value"] == 1
    assert result["metrics"]["counterfactual_pair_accuracy"]["value"] is None
    assert result["stock_five"][0]["successful_worlds"] == 5
    with pytest.raises(ValueError, match="five distinct"):
        evaluate(rows[:-1], "replay")


def test_failed_actions_count_towards_precision_and_attempts():
    rows = [_side(23), _side(71)]
    program = [dict(tool="read", path=123), *json.loads(rows[0]["answer"])]
    report = evaluate(rows, "scripted", script=program)
    assert report["metrics"]["argument_type_accuracy"]["value"] == .5
    assert report["metrics"]["tool_call_precision"]["denominator"] == 4
    assert report["metrics"]["tool_call_recall"]["denominator"] == 2
    assert report["metrics"]["task_success_rate"]["failures"] == 2
    assert report["metrics"]["json_valid_rate"]["numerator"] == 6
    assert report["metrics"]["tool_call_f1"]["value"] == pytest.approx(2 / 3)
    for name, item in report["metrics"].items():
        assert set(item) == {"value", "numerator", "denominator", "sample_count", "failures", "scope"}, name


def test_pair_input_identity_split_and_mode_conflicts_fail_closed():
    a, b = _side(23), _side(71)
    for invalid in ([a], [a, a], [a, dict(b, prompt="disclosed")], [a, dict(b, split="train")],
                    [a, dict(b, environment=deepcopy(a["environment"]))]):
        with pytest.raises(ValueError):
            evaluate(invalid, "replay")
    with pytest.raises(ValueError, match="policy"):
        evaluate([a, b], "model")
    with pytest.raises(ValueError, match="scripted"):
        evaluate([a, b], "replay", script=[])
    actions = json.loads(a["answer"])
    a["answer"] = serialize([*actions, *actions])
    assert evaluate([a, b], "replay")["passed"] == 1


def test_inference_offline_permissions_and_invalid_action_trace(tmp_path):
    args = SimpleNamespace(mode="readonly", tools=["read"], allow_write=False, confirm=False,
                           environment=None, max_steps=2, max_tool_calls=1, max_retries=0)
    env = environment(args)
    assert "goal" not in env and env["permissions"] == ["read"]
    result = run_episode("测试", env, lambda history, turn: "not JSON" if not turn else
                         serialize(dict(tool="finish", answer="无法查询")))
    assert result["trace"][0]["event"]["error_type"] == "INVALID_JSON"
    assert result["answer"] == "无法查询" and "passed" not in result
    for invalid in (["write"], ["python"], ["read", "read"]):
        args.tools = invalid
        with pytest.raises(ValueError):
            environment(args)
    args.tools = []
    assert environment(args) is None
    args.tools, args.environment = ["read"], tmp_path / "policy.json"
    args.environment.write_text('{"permissions":["write"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="simulated data"):
        environment(args)


def test_expected_steps_preserve_actual_generation_failure():
    row = _side(23)

    def limited(history, turn):
        raise GenerationLimit("REPLY_LIMIT")

    limited.last = dict(raw_text="{", tokens=1, prompt_tokens=2, prompt_sha256="same", seconds=0.1)
    result = run_episode(row["prompt"], row["environment"], limited, expected_steps=2)
    assert result["failure"] == "REPLY_LIMIT"
    assert result["generated_tokens"] == 1 and not result["passed"]


def test_default_scripted_control_uses_case_action_format():
    rows = [_side(23), _side(71)]
    for row in rows:
        row["environment"]["action_format"] = TOOL_ACTION_FORMAT
        row["prompt"] = public_prompt(row["environment"], "给出文件记录第一行的值。")
    trace = []
    evaluate(rows, "scripted", save=trace.append)
    for record in trace:
        first, last = record["trace"]
        assert json.loads(first["action"]) == {"action": {"tool": "list"}}
        assert first["event"]["execution_status"] == "ok"
        assert last["event"]["tool_name"] == "finish" and last["event"]["valid_format"]


def test_json_decoder_prefix_preserves_fragmented_utf8_and_nested_values():
    doc = '{"tool":"查询","条件":[true,false,null,1.5e-2,{"a":"\\u4e00"}]}'.encode()
    assert all(json_prefix(doc[:i]) for i in range(len(doc) + 1))
    for bad in (b'{"a":}', b'{"a":00', b'{"key":"\xff', b'[]', b'{}{}', b'{"a":"\\x'):
        assert not json_prefix(bad)


def test_json_decoder_greedy_fast_path_keeps_stable_fallback_and_rejects_masked_logits():
    import torch

    pieces = (b"x", b"{", b"{", b"}")
    tokenizer = SimpleNamespace(get_special_tokens=lambda: ["<|assistant_end|>"], encode_special=lambda _: 4,
                                get_vocab_size=lambda: 5, decode_single_token_bytes=pieces.__getitem__)
    decoder = ObjectDecoder(tokenizer)
    logits = [[20, 10, 10, 5, 0], [0, 5, 5, 20, 0], [20, 10, 10, 5, 0]]
    model = SimpleNamespace(context_policy=SimpleNamespace(check_request=lambda *a, **k: None),
                            get_device=lambda: torch.device("cpu"),
                            forward=lambda ids, **_: torch.tensor([[logits[ids.shape[-1] - 1]]]).float())
    assert list(decoder.generate(model, [0], 3, temperature=0.0, seed=0)) == [1, 3, 4]
    logits[0] = [20, -torch.inf, -torch.inf, -torch.inf, -torch.inf]
    with pytest.raises(ValueError, match="after JSON constraint"):
        list(decoder.generate(model, [0], 3, temperature=0.0, seed=0))


def test_real_dense_generation_counts_incomplete_outputs_and_context(tmp_path):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from test_checkpoint_manager import make_tokenizer, small_config

    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len, cfg.compute_dtype = 128, "float32"
    model = GPT(cfg)
    model.init_weights()
    save_checkpoint(tmp_path, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    for constrained in (False, True):
        response = ModelResponder.from_checkpoint(tmp_path, 0, reply_budget=1, constrained=constrained)
        # One token cannot contain both the answer and the stop token.
        with pytest.raises(GenerationLimit):
            response([dict(role="user", content="你好")], 0)
        assert len(response.last["token_ids"]) == response.last["tokens"] == 1
        if constrained:
            token = response.last["token_ids"][0]
            assert json_prefix(tok.decode_single_token_bytes(token))
        rows = [_side(1), _side(2)]
        report = evaluate(rows, "constrained" if constrained else "model", responder=response)
        assert report["passed"] == 0
        assert report["metrics"]["json_valid_rate"]["failures"] == 2
        assert {c["failure"] for c in report["cases"]} == {"CONTEXT_LIMIT"}
        assert len({c["initial_prompt_sha256"] for c in report["cases"]}) == 1


def test_update_audit_rejects_weight_decay_only_and_duplicate_resume():
    valid = dict(mode="rlvr", update=1, optimizer_steps=1, gradient_norm=2., parameter_delta=1.,
                 supervised_tokens=12, loss=1., reward_std=.5, advantage_std=1.,
                 successful_rollouts=1, failed_rollouts=1, total_rollouts=2, reward_sequence=[1., 0.],
                 rollouts=[{"raw_reward": 1.}, {"raw_reward": 0.}],
                 effective_trajectories=2, nonconstant_reward_groups=1, policy_loss=.2, kl_loss=0.)
    rows = [valid, dict(valid, update=2, nonconstant_reward_groups=0),
            dict(valid, update=3, optimizer_steps=0, reason="no signal")]
    report = update_report(rows)
    assert report["passed"] == 1 and report["total"] == 3
    with pytest.raises(ValueError, match="Repeated"):
        update_report([valid, valid])
    with pytest.raises(ValueError, match="Empty"):
        update_report([])


def test_agent_eval_cli_sha_and_non_overwriting_output(tmp_path):
    path, report, trace = (tmp_path / name for name in ("suite.jsonl", "report.json", "trace.jsonl"))
    path.write_text("\n".join(serialize(_side(n)) for n in (1, 2)), encoding="utf-8")
    args = [str(path), "--mode", "replay", "--report", str(report), "--trace", str(trace)]
    with patch.dict(os.environ):
        with pytest.raises(SystemExit):
            agent_eval.main([*args, "--sha256", "0" * 64])
        assert not report.exists() and not trace.exists()
        agent_eval.main([*args, "--sha256", hashlib.sha256(path.read_bytes()).hexdigest()])
    assert json.loads(report.read_bytes())["passed"] == 2
    assert len(trace.read_text(encoding="utf-8").splitlines()) == 2
    with pytest.raises(FileExistsError):
        with report_file(report):
            pytest.fail("Overwrote report")
