"""Exercise the RL entrypoint with real model/optimizer/checkpoint code on CPU."""

from dataclasses import asdict
import json
from pathlib import Path
import runpy
import sys

import pytest
import torch

from nanochat import checkpoint_manager
from nanochat import optim as nanochat_optim
from nanochat.gpt import GPT, GPTConfig
from test_checkpoint_manager import make_tokenizer


class TinyTask:
    def __init__(self, subset, split):
        self.split = split

    def __len__(self):
        return 2

    def __getitem__(self, index):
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

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def generate_batch(self, tokens, *, num_samples, max_tokens, temperature,
                       top_k, seed=None, return_metadata=False):
        # The second attempt's explicit seed is above one million.
        if return_metadata and self.fail_second_attempt and seed >= 1_000_000:
            raise RuntimeError("synthetic stop before second attempt")
        ids = [49 if index % 2 == 0 else 50 for index in range(num_samples)]
        sequences = [tokens + [token] for token in ids]
        masks = [[1] for _ in ids]
        if not return_metadata:
            return sequences, masks
        sampled = 0 if seed < 1_000_000 else 1
        metadata = [{
            "finish_reason": "length", "generated_count": 1,
            "last_token_id": token, "terminal_token_id": None,
            "generated_token_ids": [token],
            "generated_sample_masks": [sampled],
        } for token in ids]
        return sequences, masks, metadata


def _run_rl(monkeypatch, base_dir, *, resume_step=-1):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    arguments = [
        "chat_rl", "--device-type=cpu", "--model-tag=tiny", "--num-epochs=1",
        "--examples-per-step=1", "--num-samples=2", "--device-batch-size=2",
        "--max-new-tokens=1", "--eval-every=10", "--eval-examples=1",
        "--save-every=1", "--policy-probe-every=1",
        "--policy-probe-examples=1",
    ]
    if resume_step >= 0:
        arguments.append(f"--resume-from-step={resume_step}")
    else:
        arguments.extend(("--compute-dtype=float32", "--attention-backend=sdpa"))
    monkeypatch.setattr(sys, "argv", arguments)
    runpy.run_module("scripts.chat_rl", run_name="__main__")


def test_rl_zero_target_skip_and_resume_match_continuous_run(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    tokenizer = make_tokenizer()
    real_load_model = checkpoint_manager.load_model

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
            embedding_precision="C", compute_dtype="float32",
        )
        model = GPT(config).to(device)
        model.init_weights()
        model.configure_attention_backend(device, "sdpa")
        return model, tokenizer, {
            "step": 0, "checkpoint_id": "sft-fixture", "tokenizer_verified": True,
            "model_init_seed": 1234,
            "model_config": asdict(config),
            "effective_precision_policy": precision_policy.as_dict(),
        }

    monkeypatch.setattr(checkpoint_manager, "load_model", fake_source_model)
    # The production fused functions compile inductor C++ kernels. Use the same
    # eager update math here so this CPU test covers RL control flow and resume.
    monkeypatch.setattr(nanochat_optim, "adamw_step_fused",
                        nanochat_optim.adamw_step_fused.__wrapped__)
    monkeypatch.setattr(nanochat_optim, "muon_step_fused",
                        nanochat_optim.muon_step_fused.__wrapped__)
    monkeypatch.setattr("tasks.gsm8k.GSM8K", TinyTask)
    monkeypatch.setattr("nanochat.engine.Engine", TinyEngine)
    test_fingerprint = {"value": "fixture-data"}
    def fingerprint(path):
        return test_fingerprint["value"] if Path(path).parent.name == "test" else "fixture-data"
    monkeypatch.setattr("nanochat.run_identity.fingerprint_manifested_parquet", fingerprint)

    reference = tmp_path / "reference"
    TinyEngine.fail_second_attempt = False
    _run_rl(monkeypatch, reference)
    reference_dir = reference / "chatrl_checkpoints" / "tiny"
    reference_weights, _, reference_meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(
        reference_dir, 2, "cpu", load_optimizer=True,
    )
    assert reference_meta["rl_resume"]["attempt_step"] == 2
    assert reference_meta["rl_resume"]["successful_update_step"] == 1
    assert reference_meta["rl_resume"]["format_version"] == 2
    assert reference_meta["rl_resume"]["eval_data_fingerprint"] == "fixture-data"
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
    test_fingerprint["value"] = "changed-validation"
    with pytest.raises(ValueError, match="RL validation data fingerprint differs"):
        _run_rl(monkeypatch, interrupted, resume_step=1)
    test_fingerprint["value"] = "fixture-data"
    _run_rl(monkeypatch, interrupted, resume_step=1)
    resumed_weights, _, resumed_meta, _ = checkpoint_manager.load_checkpoint_with_tokenizer(
        interrupted_dir, 2, "cpu", load_optimizer=True,
    )
    assert resumed_meta["rl_resume"]["successful_update_step"] == 1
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
    assert len(updates) == 1
    assert updates[0]["successful_update_step"] == 1
    assert updates[0]["policy_probe_count"] == 1
    assert updates[0]["fixed_policy_kl_before_after"] >= 0
    assert updates[0]["sampled_parameter_update_ratio"] > 0
