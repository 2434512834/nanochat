"""Exercise the RL entrypoint with real model/optimizer/checkpoint code on CPU."""

from dataclasses import asdict
import json
import runpy
import sys

import pytest
import torch

from nanochat import checkpoint_manager
from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from nanochat import optim as nanochat_optim
from nanochat.gpt import GPT, GPTConfig
from tasks.common import Task
from test_checkpoint_manager import make_tokenizer


class TinyTask(Task):
    def __init__(self, subset, split):
        super().__init__()
        self.split = split

    def num_examples(self):
        return 3

    def get_example(self, index):
        return {"messages": [
            {"role": "user", "content": f"{index}?"},
            {"role": "assistant", "content": [{"type": "text", "text": "#### 1"}]},
        ]}

    def reward(self, conversation, text):
        return float(text == "1")

    def evaluate(self, conversation, text):
        return int(text == "1")


class TinyEngine:
    fail_second_attempt = False
    signal_first = False

    def __init__(self, model, tokenizer, context_policy, *, qsa_paged_cache=None):
        self.context_policy = context_policy
        self.model = model
        self.tokenizer = tokenizer
        self.qsa_paged_cache = qsa_paged_cache

    def generate_batch(self, tokens, *, num_samples, max_tokens, temperature,
                       top_k, enable_tools, seed=None, return_metadata=False, action_logp_observer=None):
        assert enable_tools is False
        assert max_tokens == (1 if return_metadata else 2)
        # The second attempt's explicit seed is above one million.
        if return_metadata and self.fail_second_attempt and seed >= 1_000_000:
            raise RuntimeError("synthetic stop before second attempt")
        ids = [49 if index % 2 == 0 else 50 for index in range(num_samples)]
        sequences = [tokens + [token] for token in ids]
        masks = [[1] for _ in ids]
        if not return_metadata:
            return sequences, masks
        sampled = int((seed < 1_000_000) == self.signal_first)
        if sampled and action_logp_observer:
            action_logp_observer(tuple(range(num_samples)), torch.full((num_samples,), -5.))
        metadata = [{
            "finish_reason": "length", "generated_count": 1,
            "last_token_id": token, "terminal_token_id": None,
            "generated_token_ids": [token],
            "generated_sample_masks": [sampled],
        } for token in ids]
        return sequences, masks, metadata


def _run_rl(monkeypatch, base_dir, *, resume_step=-1, signal_limit=16, audit=False, extra_args=(), default_batch=False):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    arguments = [
        "chat_rl", "--device-type=cpu", "--model-tag=tiny", "--num-epochs=1",
        "--examples-per-step=1", "--num-samples=2", "--device-batch-size=2",
        "--max-new-tokens=1", "--eval-max-new-tokens=2", "--eval-every=10", "--eval-examples=1",
        "--save-every=60" if signal_limit == 1 else "--save-every=1", "--policy-probe-every=1",
        f"--max-no-signal-windows={signal_limit}", "--eval-samples=1",
        "--policy-probe-examples=1",
    ]
    if default_batch:
        arguments.remove("--examples-per-step=1")
        arguments.remove("--num-samples=2")
    if audit:
        arguments.extend(["--audit-logp", "--audit-trajectories"])
    if resume_step >= 0:
        arguments.append(f"--resume-from-step={resume_step}")
    else:
        arguments.extend(("--compute-dtype=float32", "--attention-backend=sdpa"))
    monkeypatch.setattr(sys, "argv", arguments + list(extra_args))
    runpy.run_module("scripts.chat_rl", run_name="__main__")


def _configure_tiny_rl(monkeypatch, dsa_top_k=None, **model_options):
    # TinyTask supplies all examples; don't require an unrelated GSM8K cache.
    monkeypatch.delenv("NANOCHAT_OFFLINE", raising=False)
    torch.set_num_threads(1)
    tokenizer = make_tokenizer()
    real_load_model = checkpoint_manager.load_model
    policy_forward_calls = []
    real_forward = GPT.forward
    source_fingerprint = {"value": "a" * 64}

    def track_policy_forward(model, *args, **kwargs):
        if kwargs.get("loss_reduction") == "none":
            policy_forward_calls.append(kwargs.get("sparse_lm_head_capacity"))
        return real_forward(model, *args, **kwargs)

    monkeypatch.setattr(GPT, "forward", track_policy_forward)

    def fake_source_model(source, device, phase, *, model_tag, step,
                          attention_backend, precision_policy):
        if source == "rl":
            return real_load_model(
                source, device, phase, model_tag=model_tag, step=step,
                attention_backend=attention_backend, precision_policy=precision_policy,
            )
        assert source == "sft"
        torch.manual_seed(1234)
        config = GPTConfig(
            sequence_len=32, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
            n_head=1, n_kv_head=1, n_embd=32, window_pattern="L",
            dsa_top_k=dsa_top_k, **model_options,
            embedding_precision="C", compute_dtype="float32",
        )
        model = GPT(config).to(device)
        model.init_weights()
        model.configure_attention_backend(device, "sdpa")
        tokenizer_sha = checkpoint_manager.tokenizer_sha256(tokenizer)
        return model, tokenizer, {
            "step": 0, "checkpoint_id": "a" * 32, "source_checkpoint_id": "b" * 32,
            "tokenizer_verified": True,
            "model_init_seed": 1234,
            "model_config": asdict(config),
            "effective_precision_policy": precision_policy.as_dict(),
            "chat_protocol": chat_protocol_record(), "tokenizer": {"sha256": tokenizer_sha},
            "sft_resume": {"format_version": 3, "data_fingerprint": "fixture-sft-data",
                           "chat_binding": chat_resume_binding(tokenizer_sha),
                           "config": {"validation_partition": {
                "version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
                "gsm8k": {"source_split": "train", "source_size": 3,
                          "train_stop": 2, "dev_start": 2, "dev_size": 1,
                          "source_fingerprint": source_fingerprint["value"]},
            }}},
        }

    monkeypatch.setattr(checkpoint_manager, "load_model", fake_source_model)
    # The production fused functions compile inductor C++ kernels. Use the same
    # eager update math here so this CPU test covers RL control flow and resume.
    monkeypatch.setattr(nanochat_optim, "adamw_step_fused",
                        nanochat_optim.adamw_step_fused.__wrapped__)
    monkeypatch.setattr(nanochat_optim, "muon_step_fused",
                        nanochat_optim.muon_step_fused.__wrapped__)
    monkeypatch.setattr("eval.gsm8k.GSM8K", TinyTask)
    monkeypatch.setattr("nanochat.engine.Engine", TinyEngine)
    def fingerprint(path):
        return source_fingerprint["value"]
    monkeypatch.setattr("nanochat.run_identity.fingerprint_manifested_parquet", fingerprint)
    return source_fingerprint, policy_forward_calls


def test_rl_default_one_microbatch(tmp_path, monkeypatch):
    _, calls = _configure_tiny_rl(monkeypatch)
    _run_rl(monkeypatch, tmp_path, default_batch=True)
    directory = tmp_path / "chatrl_checkpoints" / "tiny"
    _, _, meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(directory, 2, "cpu")
    config = meta["rl_resume"]["config"]
    assert config["examples_per_step"] == 1
    assert config["num_samples"] == config["device_batch_size"] == 2
    assert calls == [None]


def test_rl_active_only_resume_restores_training_and_probe_projection(tmp_path, monkeypatch):
    _, calls = _configure_tiny_rl(monkeypatch)
    monkeypatch.setattr(TinyEngine, "fail_second_attempt", True)
    with pytest.raises(RuntimeError, match="synthetic stop"):
        _run_rl(monkeypatch, tmp_path, audit=True, extra_args=("--rl-active-only", "--audit-logp-update"))
    assert calls == []
    monkeypatch.setattr(TinyEngine, "fail_second_attempt", False)
    _run_rl(monkeypatch, tmp_path, resume_step=1, extra_args=("--resume",))
    assert calls == [2, 2, 2]  # Training, pre-update replay, post-update replay.
    directory = tmp_path / "chatrl_checkpoints" / "tiny"
    _, _, meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(directory, 2, "cpu")
    assert meta["rl_resume"]["config"]["rl_active_only"] is True
    assert meta["rl_resume"]["successful_update_step"] == 1


@pytest.mark.parametrize("dsa_top_k", [None, 128])
def test_rl_zero_target_skip_and_resume_match_continuous_run(tmp_path, monkeypatch, dsa_top_k):
    source_fingerprint, policy_forward_calls = _configure_tiny_rl(monkeypatch, dsa_top_k)
    reference = tmp_path / "reference"
    TinyEngine.fail_second_attempt = False
    _run_rl(monkeypatch, reference)
    assert policy_forward_calls == [None]
    reference_dir = reference / "chatrl_checkpoints" / "tiny"
    reference_weights, _, reference_meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(
        reference_dir, 2, "cpu", load_optimizer=True,
    )
    assert reference_meta["rl_resume"]["attempt_step"] == 2
    assert reference_meta["source_checkpoint_id"] == reference_meta["parent_checkpoint_id"] == "a" * 32
    if dsa_top_k:
        assert reference_meta["model_config"]["dsa_backward"] == "visible"
    assert reference_meta["rl_resume"]["successful_update_step"] == 1
    assert reference_meta["rl_resume"]["format_version"] == 3
    assert len(reference_meta["rl_resume"]["eval_data_fingerprint"]) == 64
    assert reference_meta["rl_resume"]["validation_partition"]["gsm8k"]["dev_start"] == 2
    assert reference_meta["rl_resume"]["eval_fingerprint_lineage_verified"] is True

    interrupted = tmp_path / "interrupted"
    TinyEngine.fail_second_attempt = True
    with pytest.raises(RuntimeError, match="synthetic stop"):
        _run_rl(monkeypatch, interrupted)
    interrupted_dir = interrupted / "chatrl_checkpoints" / "tiny"
    _, step_one_optimizer, step_one_meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(
        interrupted_dir, 1, "cpu", load_optimizer=True,
    )
    assert step_one_meta["rl_resume"]["attempt_step"] == 1
    assert step_one_meta["rl_resume"]["successful_update_step"] == 0
    assert step_one_meta["rl_resume"]["rank_states"][0]["local_example_cursor"] == 1
    assert step_one_optimizer["state"] == {}

    TinyEngine.fail_second_attempt = False
    assert step_one_meta["rl_resume"]["config"]["tools"] == "off"
    configured_load_model = checkpoint_manager.load_model

    def load_without_tools(*args, **kwargs):
        model, tokenizer, meta = configured_load_model(*args, **kwargs)
        del meta["rl_resume"]["config"]["tools"]
        return model, tokenizer, meta

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_manager, "load_model", load_without_tools)
        with pytest.raises(ValueError, match="missing frozen option tools"):
            _run_rl(monkeypatch, interrupted, resume_step=1)

    source_fingerprint["value"] = "b" * 64
    with pytest.raises(ValueError, match="RL checkpoint train/dev partition differs"):
        _run_rl(monkeypatch, interrupted, resume_step=1)
    source_fingerprint["value"] = "a" * 64

    def load_legacy(*args, **kwargs):
        model, tokenizer, meta = configured_load_model(*args, **kwargs)
        del meta["rl_resume"]["config"]["rl_active_only"]
        return model, tokenizer, meta

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_manager, "load_model", load_legacy)
        with pytest.raises(SystemExit):
            _run_rl(patch, interrupted, resume_step=1, extra_args=("--rl-active-only",))
        _run_rl(patch, interrupted, resume_step=1)
    resumed_weights, _, resumed_meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(
        interrupted_dir, 2, "cpu", load_optimizer=True,
    )
    assert resumed_meta["rl_resume"]["successful_update_step"] == 1
    assert resumed_meta["source_checkpoint_id"] == step_one_meta["source_checkpoint_id"] == "a" * 32
    assert resumed_meta["parent_checkpoint_id"] == step_one_meta["checkpoint_id"]
    assert resumed_meta["rl_resume"]["rank_states"][0]["local_example_cursor"] == 2
    assert reference_weights.keys() == resumed_weights.keys()
    for key in reference_weights:
        assert torch.equal(reference_weights[key], resumed_weights[key]), key
    event_files = list((interrupted_dir / "run_records").rglob("events.jsonl"))
    events = [json.loads(line) for path in event_files
              for line in path.read_text(encoding="utf-8").splitlines()]
    assert any(row["event"] == "rollout_skipped" and
               row["reason"] == "zero_valid_targets" and
               row["successful_update_step"] == 0 for row in events)
    updates = [row for row in events if row["event"] == "update"]
    assert any(row["event"] == "evaluation" and row["step"] == 2 and
               row["successful_update_step"] == 1 for row in events)
    assert len(updates) == 1
    assert updates[0]["successful_update_step"] == 1
    assert updates[0]["policy_probe_count"] == 1
    assert updates[0]["fixed_policy_kl_before_after"] >= 0
    assert updates[0]["sampled_parameter_update_ratio"] > 0
    from scripts.rl_audit import verify_resume, review
    verified = verify_resume(interrupted_dir, 2)
    assert verified["complete"] and verified["successful_updates"] == 1
    assert updates[0]["truncation_rate"] == 1.0
    assert updates[0]["truncated_accuracy"] == 0.5
    assert updates[0]["completed_accuracy"] is None
    resumed_events = [e for e in events if e["attempt_id"] == updates[0]["attempt_id"]]
    assert review(resumed_events)["passed"]
    audited = tmp_path / "audited"
    calls_before_audit = len(policy_forward_calls)
    _run_rl(monkeypatch, audited, audit=True)
    assert len(policy_forward_calls) == calls_before_audit + 1
    audited_dir = audited / "chatrl_checkpoints" / "tiny"
    weights, _, audit_meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(audited_dir, 2, "cpu")
    assert all(torch.equal(weights[k], v) for k, v in reference_weights.items())
    assert audit_meta["rl_resume"]["rank_states"] == reference_meta["rl_resume"]["rank_states"]
    from scripts.rl_audit import read_rows
    from experiments.rl_overlong import shadow_lengths
    audit_events = read_rows(next(audited_dir.rglob("events.jsonl")))
    manifest = json.loads(next((audited_dir / "run_records").rglob("manifest.json")).read_text(encoding="utf-8"))
    assert manifest["effective_config"]["eval_max_new_tokens"] == 2
    assert manifest["effective_config"]["audit_logp_update"] is False
    assert review(audit_events, max_logp_gap=100)["passed"]
    assert not review(audit_events, max_logp_gap=0)["passed"]
    groups = read_rows(next(audited_dir.rglob("trajectories_rank0.jsonl")))
    baseline = shadow_lengths(groups)["variants"]
    assert set(baseline) == {"baseline"}
    assert baseline["baseline"]["rows"] == 4
    shaped = shadow_lengths(groups, mode="shaping", penalty=.2)["variants"]
    assert set(shaped) == {"baseline", "soft_last_10_percent"}
    assert shaped["soft_last_10_percent"]["rows"] == 4
    filtered = shadow_lengths(groups, mode="filtering")["variants"]
    assert set(filtered) == {"baseline", "exclude_length"}
    assert filtered["exclude_length"]["excluded_groups"] == 2
    assert baseline["baseline"] == shaped["baseline"] == filtered["baseline"]

    threshold = tmp_path / "threshold"
    with monkeypatch.context() as patch:
        with pytest.raises(RuntimeError, match="no learning signal"):
            _run_rl(patch, threshold, signal_limit=1)
    saved = threshold / "chatrl_checkpoints" / "tiny" / "labels.json"
    assert json.loads(saved.read_text())["latest"]["step"] == 1

    no_signal = tmp_path / "no-signal"
    with monkeypatch.context() as patch:
        patch.setattr(TinyTask, "reward", lambda *_: 0.0)
        with pytest.raises(RuntimeError, match="without a successful optimizer update"):
            _run_rl(patch, no_signal)
    no_signal_dir = no_signal / "chatrl_checkpoints" / "tiny"
    labels = json.loads((no_signal_dir / "labels.json").read_text(encoding="utf-8"))
    assert labels["latest"]["step"] == 2
    assert "final" not in labels
    _, _, failure_meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(
        no_signal_dir, 2, "cpu", load_optimizer=True,
    )
    assert failure_meta["rl_resume"]["successful_update_step"] == 0
    event_files = (no_signal_dir / "run_records").rglob("events.jsonl")
    events = [json.loads(line) for path in event_files
              for line in path.read_text(encoding="utf-8").splitlines()]
    assert any(row["event"] == "finished" and row["status"] == "no_learning_signal" for row in events)

    original_example = TinyTask.get_example

    def reject_generation(*args, **kwargs):
        pytest.fail("RL generated tokens before rejecting an overlong scheduled prompt")

    monkeypatch.setattr(TinyEngine, "generate_batch", reject_generation)
    for physical_index, view in ((1, "train"), (2, "dev")):
        def with_overlong_prompt(task, index):
            conversation = original_example(task, index)
            if index == physical_index:
                conversation["messages"][0]["content"] = "x " * 40
            return conversation

        monkeypatch.setattr(TinyTask, "get_example", with_overlong_prompt)
        rejected_run = tmp_path / f"oversized-{view}"
        with pytest.raises(RuntimeError, match=rf"prompt_preflight failed: .*RL {view} example"):
            _run_rl(monkeypatch, rejected_run)
        assert not list(rejected_run.rglob("meta_*.json"))


def test_rl_no_signal_limit_on_last_attempt_cannot_be_promoted(tmp_path, monkeypatch):
    from scripts.rl_audit import verify_resume

    _configure_tiny_rl(monkeypatch)
    monkeypatch.setattr("nanochat.cooperative_stop.StopSignals.install", lambda self: None)
    monkeypatch.setattr(TinyEngine, "signal_first", True)
    directory = tmp_path / "chatrl_checkpoints" / "tiny"
    for step in (-1, 2):
        with pytest.raises(RuntimeError, match="no learning signal"):
            _run_rl(monkeypatch, tmp_path, resume_step=step, signal_limit=1)
        labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
        assert labels["latest"]["step"] == 2
        assert "final" not in labels
        result = verify_resume(directory, 2)
        assert result["successful_updates"] == 1
        assert not result["complete"]


@pytest.mark.parametrize("interruption", ["evaluation_error", "stop_signal", "shutdown_error"])
def test_rl_final_label_waits_for_successful_terminal_evaluation(tmp_path, monkeypatch, interruption):
    from eval.gsm8k import run_gsm8k_eval
    from nanochat.cooperative_stop import StopSignals
    from scripts.rl_audit import verify_resume

    _configure_tiny_rl(monkeypatch)
    signals = StopSignals()
    evaluations = 0

    def interrupt_final_eval(*args, **kwargs):
        nonlocal evaluations
        evaluations += 1
        if evaluations == 2:
            if interruption == "evaluation_error":
                raise RuntimeError("synthetic terminal evaluation failure")
            if interruption == "stop_signal":
                signals.requested = True
        return run_gsm8k_eval(*args, **kwargs)

    def fail_shutdown(self):
        raise RuntimeError("synthetic shutdown failure")

    with monkeypatch.context() as patch:
        patch.setattr("eval.gsm8k.run_gsm8k_eval", interrupt_final_eval)
        patch.setattr("nanochat.cooperative_stop.StopSignals", lambda: signals)
        patch.setattr(signals, "install", lambda: None)
        if interruption == "evaluation_error":
            with pytest.raises(RuntimeError, match="synthetic terminal evaluation failure"):
                _run_rl(patch, tmp_path)
        elif interruption == "shutdown_error":
            patch.setattr("nanochat.common.DummyWandb.finish", fail_shutdown)
            with pytest.raises(RuntimeError, match="synthetic shutdown failure"):
                _run_rl(patch, tmp_path)
        else:
            _run_rl(patch, tmp_path)

    directory = tmp_path / "chatrl_checkpoints" / "tiny"
    labels_path = directory / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    assert labels["latest"]["step"] == 2 and "final" not in labels
    assert not verify_resume(directory, 2)["complete"]
    _run_rl(monkeypatch, tmp_path, resume_step=2)
    assert json.loads(labels_path.read_text(encoding="utf-8"))["final"] == labels["latest"]
    assert verify_resume(directory, 2)["complete"]


def test_rl_router_bias_follows_successful_updates(tmp_path, monkeypatch):
    _configure_tiny_rl(monkeypatch, experts=4, router_bias_rate=.05)
    _run_rl(monkeypatch, tmp_path)
    directory = tmp_path / "chatrl_checkpoints" / "tiny"
    for step in (1, 2):
        state, _, meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(directory, step, "cpu")
        bias = state["transformer.h.0.mlp.route_bias"]
        assert meta["rl_resume"]["successful_update_step"] == step - 1
        assert bool(bias.any()) == (step == 2)
