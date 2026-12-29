from dataclasses import asdict
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path
from nanochat.base_rng import capture_base_rng
from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding

import pytest
from nanochat.checkpoint_retention import plan_checkpoint_retention
import torch

from nanochat import checkpoint_manager
from nanochat.dataset import BASE_VALIDATION_PROTOCOL
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
from tokenizer_test_helpers import make_tokenizer


def write_legacy_checkpoint(directory, step, weights, metadata):
    torch.save(weights, directory / f"model_{step:06d}.pt")
    (directory / f"meta_{step:06d}.json").write_text(json.dumps(metadata), encoding="utf-8")


def small_config(tokenizer):
    return GPTConfig(sequence_len=8, vocab_size=tokenizer.get_vocab_size(), n_layer=1, n_head=1,
                     n_kv_head=1, n_embd=32, window_pattern="L")


def checkpoint_weights_fixture(tokenizer, value=1, *, dtype=torch.float32):
    """A native model layout with a scalar marker for storage and fault tests."""
    with torch.random.fork_rng(devices=[]):
        weights = GPT(small_config(tokenizer)).state_dict()
    weights["smear_lambda"] = torch.full((1,), value, dtype=dtype)
    return weights


def base_resume_metadata(world_size=1, *, total=8):
    """Small but resumable boundaries for storage and fault-injection tests."""
    return {
        "precision_policy": {"device": "cpu", "compute_dtype": "float32"},
        "user_config": {"warmup_steps": 0, "warmdown_ratio": 0.5, "final_lr_frac": 0.1},
        "optimizer_lr_policy": {"version": 2},
        "training_schedule": {
            "num_iterations": total, "total_batch_size": 8 * world_size, "grad_accum_steps": 1,
            "warmup_steps": 0, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "lr_policy": "nanochat-linear-v1",
            "lr_update_endpoint": True, "weight_decay_scaled": 0.0,
            "effective_muon_decay": 0.0, "data_shuffle_seed": 42,
        },
        "validation_data_fingerprint": "a" * 64,
        "validation_protocol": BASE_VALIDATION_PROTOCOL,
        "val_bpb": None,
        "loop_state": {
            "rng_version": 2, "torch_rng_states": [capture_base_rng("cpu", r) for r in range(world_size)],
            "min_val_bpb": None, "smooth_train_loss": 0.0, "total_training_time": 0.0,
        },
        "dataloader": {"states": [
            {"version": 2, "config": {"rank": r, "world_size": world_size, "shuffle_seed": 42,
                                      "split": "train", "dataset_signature": "a" * 64,
                                      "packing_algorithm": "fifo_bestfit_v1"},
             "cursor": {"epoch": 1, "group_pos": r, "row_pos": 0},
             "epoch": 1, "pq_idx": 0, "rg_idx": r, "buffer": [], "buffer_offsets": [],
             "empty_rank": False, "bad_sample_stats": {},
             "read_epoch_progress": {"epoch": None, "accepted": 0, "complete_from_start": True}}
            for r in range(world_size)
        ]},
    }


def sft_resume_metadata(tokenizer, step, parent_id):
    from scripts.chat_sft_core import ConversationPacker, capture_training_rng
    from scripts.sft_admission import STEP_DATA_POLICY

    chat = chat_resume_binding(checkpoint_manager.tokenizer_sha256(tokenizer))
    binding = {"chat": chat, "data_fingerprint": "a" * 64, "split": "train"}
    packer = ConversationPacker([0], None, tokenizer.get_bos_token_id(), 9, 1, data_binding=binding)
    return {
        "chat_protocol": chat_protocol_record(), "sft_parent_id": parent_id,
        "precision_policy": {"device": "cpu", "compute_dtype": "float32"},
        "sft_resume": {
            "format_version": 3, "step": step, "chat_binding": chat,
            "data_fingerprint": binding["data_fingerprint"], "rng_lineage_verified": True,
            "config": {"world_size": 1, "device_type": "cpu", "compute_dtype": "torch.float32",
                       "data_budget_policy": STEP_DATA_POLICY, "num_iterations": 4,
                       "lr_policy": "nanochat-linear-update-v2", "sft_lr_multiplier": 1., "warmup_steps": 0,
                       "warmdown_ratio": 0.5, "final_lr_frac": 0.0},
            "lr_total_steps": 4,
            "optimizer_groups": [{"kind": "adamw", "initial_lr": 0.01}],
            "committed_examples": step, "committed_targets": step, "processed_input_tokens": 8 * step,
            "skipped_empty_windows": 0, "epoch_exhausted": False, "smooth_train_loss": 1.0,
            "total_training_time": 0.0, "min_val_bpb": None, "last_val_bpb": None,
            "rank_states": [{"rank": 0, "rng": capture_training_rng("cpu"), "packer": packer.state_dict(),
                             "backward_counts": {}, "committed_counts": {},
                             "task_target_counts": {}, "source_target_counts": {}}],
        },
    }


def optimizer_fixture(**markers):
    return {"state": {0: {"step": 1, "exp_avg": torch.zeros(1), "exp_avg_sq": torch.ones(1)}},
            "param_groups": [{"kind": "adamw", "params": [0], "initial_lr": 0.01, "lr": 0.01}], **markers}


def save(directory, step, tokenizer, *, optimizer=None, weights=None):
    metadata = {"model_config": asdict(small_config(tokenizer))}
    if weights is None:
        weights = checkpoint_weights_fixture(tokenizer, step)
    checkpoint_manager.save_checkpoint(directory, step, weights, optimizer, metadata, tokenizer=tokenizer)


def test_checkpoint_summary_reads_bound_groups_without_modifying_checkpoint(tmp_path):
    from scripts.inspect_checkpoint import summarize_checkpoint

    tokenizer = make_tokenizer()
    directory = tmp_path / "base_checkpoints" / "test"
    config = small_config(tokenizer)
    model = GPT(config)
    optimizer = model.setup_optimizer()
    optimizer.param_groups[0]["lr"] *= 0.25
    save(directory, 2, tokenizer, optimizer=optimizer.state_dict(), weights=model.state_dict())
    before = {path: path.stat().st_mtime_ns for path in directory.rglob("*")}
    report = summarize_checkpoint(tmp_path, "base", "test", 2)
    assert report["tokenizer_sha256"] == checkpoint_manager.tokenizer_sha256(tokenizer)
    assert report["model_parameters"] == model.num_scaling_params()["total"]
    assert report["global_step"] == 2 and report["stage"] == "base"
    assert report["optimizer_type"] == ["adamw", "muon"]
    group = report["learning_rate_groups"][0]
    assert group["saved_lr"] == group["initial_lr"] * 0.25
    assert report["validation_metrics"] is None
    assert {path: path.stat().st_mtime_ns for path in directory.rglob("*")} == before


def test_checkpoint_labels_share_verified_steps_without_removing_history(tmp_path):
    tokenizer = make_tokenizer()
    metric = {"name": "val_bpb", "value": 1.0, "direction": "min",
              "protocol": {"split": "dev", "version": 1}}
    checkpoint_manager.save_checkpoint(
        tmp_path, 1, checkpoint_weights_fixture(tokenizer), optimizer_fixture(step=1),
        base_resume_metadata() | {"model_config": asdict(small_config(tokenizer))}, tokenizer=tokenizer,
    )
    labels = checkpoint_manager.publish_checkpoint_labels(
        tmp_path, 1, best_metric=metric,
    )
    assert labels["latest"]["step"] == labels["best"]["step"] == 1
    save(tmp_path, 2, tokenizer)
    labels = checkpoint_manager.publish_checkpoint_labels(
        tmp_path, 2, final=True, require_optimizer=False,
    )
    assert labels["latest"]["step"] == 1 and labels["final"]["step"] == 2
    assert labels["best"]["step"] == 1
    assert (tmp_path / "model_000001.pt").exists()
    with pytest.raises(checkpoint_manager.CheckpointError, match="protocol differs"):
        checkpoint_manager.publish_checkpoint_labels(
            tmp_path, 2, best_metric={**metric, "protocol": {"split": "test"}},
            require_optimizer=False,
        )
    (tmp_path / "model_000002.pt").write_bytes(b"corrupt")
    with pytest.raises(checkpoint_manager.CheckpointError, match="do not match"):
        checkpoint_manager.publish_checkpoint_labels(tmp_path, 2, require_optimizer=False)


def test_base_best_label_rejects_validation_protocol_migration(tmp_path):
    tokenizer = make_tokenizer()
    metric = {"name": "val_bpb", "direction": "min", "value": 1.0}
    run = {"run_id": "a" * 32}
    old_protocol = "finite-one-pass-v1"
    protocols = (old_protocol, BASE_VALIDATION_PROTOCOL, BASE_VALIDATION_PROTOCOL)
    for step, validation_protocol in enumerate(protocols, start=1):
        checkpoint_manager.save_checkpoint(
            tmp_path, step, checkpoint_weights_fixture(tokenizer, step), None,
            {"model_config": asdict(small_config(tokenizer)), "run_identity": run,
             "validation_protocol": validation_protocol}, tokenizer=tokenizer,
        )

    checkpoint_manager.publish_checkpoint_labels(tmp_path, 1, require_optimizer=False, best_metric={
        **metric, "protocol": {"validation_protocol": old_protocol, "eval_steps": 1},
    })
    new_metric = {**metric, "value": 2.0,
                  "protocol": {"validation_protocol": BASE_VALIDATION_PROTOCOL, "eval_steps": 1}}
    with pytest.raises(checkpoint_manager.CheckpointError, match="protocol differs"):
        checkpoint_manager.publish_checkpoint_labels(tmp_path, 2, best_metric=new_metric, require_optimizer=False)
    assert json.loads((tmp_path / "labels.json").read_text())["best"]["step"] == 1
    with pytest.raises(checkpoint_manager.CheckpointError, match="protocol differs"):
        checkpoint_manager.publish_checkpoint_labels(tmp_path, 3, require_optimizer=False, best_metric={
            **new_metric, "protocol": {**new_metric["protocol"], "eval_steps": 2},
        })


def _interrupted_terminal_checkpoint(directory, *, terminal_step=2, status="signal_stopped", **extra):
    tokenizer = make_tokenizer()
    resume = base_resume_metadata(total=terminal_step)
    rng = resume["loop_state"]["torch_rng_states"]
    checkpoint_manager.save_checkpoint(
        directory, 2, checkpoint_weights_fixture(tokenizer), optimizer_fixture(),
        {**resume, **extra, "model_config": asdict(small_config(tokenizer)), "step": 2, "val_bpb": 2.0,
         "loop_state": {**resume["loop_state"], "min_val_bpb": 2.0, "smooth_train_loss": 3.0},
         "optimization_run": {"status": status, "final_evaluation_complete": False}},
        tokenizer=tokenizer,
    )
    metadata = json.loads((directory / "meta_000002.json").read_text())
    arguments = {
        "checkpoint_id": metadata["checkpoint_id"],
        "evaluation": {"val_bpb": 1.0, "validation_protocol": "finite-one-pass-v1",
                       "validation_data_fingerprint": "a" * 64, "validation_details": {"bpb": 1.0}},
        "loop_updates": {"min_val_bpb": 1.0, "torch_rng_states": rng},
        "final_evaluation_complete": True,
    }
    return metadata, arguments


@pytest.mark.parametrize("problem", ["identity", "nonterminal", "fields", "rng", "nonfinite"])
def test_terminal_completion_rejects_mismatched_or_unsafe_updates(tmp_path, problem):
    _, arguments = _interrupted_terminal_checkpoint(tmp_path, terminal_step=3 if problem == "nonterminal" else 2)
    before = (tmp_path / "meta_000002.json").read_bytes()
    if problem == "identity":
        arguments["checkpoint_id"] = "0" * 32
    elif problem == "fields":
        arguments["loop_updates"]["smooth_train_loss"] = 0.0
    elif problem == "rng":
        arguments["loop_updates"]["torch_rng_states"] = [{"cpu": [0], "cuda": None}]
    elif problem == "nonfinite":
        arguments["evaluation"]["validation_details"]["bpb"] = float("nan")
    with pytest.raises(checkpoint_manager.CheckpointError):
        checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, **arguments)
    assert (tmp_path / "meta_000002.json").read_bytes() == before


def test_terminal_completion_is_atomic_and_preserves_step_identity(tmp_path, monkeypatch):
    original, arguments = _interrupted_terminal_checkpoint(tmp_path)
    metadata_path = tmp_path / "meta_000002.json"
    before = metadata_path.read_bytes()
    files = {path.name: path.read_bytes() for path in tmp_path.glob("*.pt")}
    original_replace = checkpoint_manager.os.replace
    with monkeypatch.context() as patch:
        def fail_publication(source, destination):
            if Path(destination) == metadata_path:
                raise OSError("injected metadata publication failure")
            return original_replace(source, destination)
        patch.setattr(checkpoint_manager.os, "replace", fail_publication)
        with pytest.raises(checkpoint_manager.CheckpointError, match="injected"):
            checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, **arguments)
    assert metadata_path.read_bytes() == before
    assert not list(tmp_path.glob(".meta-finalize-*.tmp"))

    result = checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, **arguments)
    for key in ("checkpoint_id", "checkpoint_manifest", "dataloader", "model_config", "tokenizer"):
        assert result[key] == original[key]
    assert result["loop_state"]["smooth_train_loss"] == 3.0
    assert result["optimization_run"]["status"] == "complete"
    for name, content in files.items():
        assert (tmp_path / name).read_bytes() == content
    completed = metadata_path.read_bytes()
    checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, **arguments)
    assert metadata_path.read_bytes() == completed


@pytest.mark.parametrize("device_type", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_build_model_assigns_current_checkpoint_without_initializing_weights(tmp_path, monkeypatch, device_type):
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    with torch.device(device_type):
        reference = GPT(config)
        rotary_reference = (reference if device_type != "cpu" else GPT(
            GPTConfig(**(asdict(config) | {"compute_dtype": "float32"}))
        ))
    device = reference.get_device()
    weights = reference.state_dict()
    weights["transformer.wte.weight"] = weights["transformer.wte.weight"].bfloat16()
    save(tmp_path, 1, tokenizer, weights=weights)

    def unexpected_initialization(*args, **kwargs):
        pytest.fail("Loading a checkpoint must not allocate or initialize fresh model weights")

    monkeypatch.setattr(GPT, "to_empty", unexpected_initialization)
    monkeypatch.setattr(GPT, "init_weights", unexpected_initialization)
    model, _, meta = checkpoint_manager.build_model(
        tmp_path, 1, device, phase="eval", attention_backend="sdpa",
    )

    assert meta["tokenizer_verified"] is True
    assert not model.training
    assert model.config.window_pattern == "L"
    assert model.config.backout_mode == "midpoint"
    embedding = weights["transformer.wte.weight"]
    expected_embedding = embedding.float() if model.compute_dtype == torch.float32 else embedding
    torch.testing.assert_close(model.transformer.wte.weight, expected_embedding)
    torch.testing.assert_close(model.resid_lambdas, reference.resid_lambdas)
    torch.testing.assert_close(model.x0_lambdas, reference.x0_lambdas)
    torch.testing.assert_close(model.cos, rotary_reference.cos, atol=0, rtol=0)
    torch.testing.assert_close(model.sin, rotary_reference.sin, atol=0, rtol=0)
    assert {"cos", "sin"}.isdisjoint(model.state_dict())


def test_checkpoints_share_snapshot_and_transfer_between_stages(tmp_path, monkeypatch):
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["aa aa bb bb 你好"] * 4), vocab_size=267)
    digest = checkpoint_manager.tokenizer_sha256(tokenizer)
    weights = GPT(small_config(tokenizer)).state_dict()
    base = tmp_path / "base"
    save(base, 1, tokenizer, optimizer={"test": 1}, weights=weights)
    save(base, 2, tokenizer, weights=weights)
    snapshot_path = base / "tokenizers" / f"{digest}.json"
    assert list((base / "tokenizers").glob("*.json")) == [snapshot_path]
    snapshot = json.loads(snapshot_path.read_bytes())
    assert snapshot["format_version"] == 2
    assert snapshot["encoding_behavior_version"] == 2
    assert snapshot["special_token_registry_version"] == 1
    assert snapshot["bos_token_id"] == 256

    def unexpected_global_tokenizer():
        pytest.fail("A bound checkpoint should load without the global tokenizer")

    monkeypatch.setattr("nanochat.tokenizer.get_tokenizer", unexpected_global_tokenizer)
    copied = tmp_path / "copied"
    shutil.copytree(base, copied, ignore=shutil.ignore_patterns("optim_*"))
    device = torch.device("cpu")
    for directory, step, next_stage in ((copied, 1, "sft"), (tmp_path / "sft", 2, "rl")):
        model, restored, meta = checkpoint_manager.build_model(directory, step, device, phase="eval")
        assert restored.encode("aa你好bb") == tokenizer.encode("aa你好bb")
        assert restored.get_bos_token_id() == 256
        assert meta["tokenizer_verified"] is True
        assert meta["tokenizer"]["sha256"] == digest
        save(tmp_path / next_stage, step + 1, restored, weights=model.state_dict())
    _, _, meta, restored = checkpoint_manager.load_checkpoint_with_tokenizer(tmp_path / "rl", 3, device)
    assert meta["tokenizer"]["sha256"] == checkpoint_manager.tokenizer_sha256(restored) == digest


@pytest.mark.parametrize("change", ["rank", "regex", "special", "bos"])
def test_weights_reject_compatible_size_with_different_tokenizer(tmp_path, change):
    tokenizer = make_tokenizer()
    if change in ("special", "bos"):
        snapshot = json.loads(tokenizer.to_snapshot_bytes())
        if change == "special":
            first, second = snapshot["special_tokens"][:2]
            first[1], second[1] = second[1], first[1]
        else:
            snapshot["bos_token"] = "<|user_start|>"
        data = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
    else:
        other = make_tokenizer(change)
        assert tokenizer.get_vocab_size() == other.get_vocab_size()
        data = other.to_snapshot_bytes()
    save(tmp_path, 1, tokenizer)
    meta_path = tmp_path / "meta_000001.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(data).hexdigest()
    (tmp_path / "tokenizers" / f"{digest}.json").write_bytes(data)
    meta["tokenizer"]["sha256"] = digest
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    error = {
        "regex": "Unapproved tokenizer",
        "special": "Tokenizer special IDs do not match",
        "bos": "Tokenizer snapshot must declare BOS",
        "rank": "model tokenizer SHA-256 mismatch",
    }[change]
    with pytest.raises(checkpoint_manager.CheckpointError, match=error):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_rejects_bad_snapshot_before_reading_weights(tmp_path, monkeypatch, damage):
    tokenizer = make_tokenizer()
    save(tmp_path, 1, tokenizer)
    path = tmp_path / "tokenizers" / f"{checkpoint_manager.tokenizer_sha256(tokenizer)}.json"
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes() + b"\n")

    def unexpected_weights(*args, **kwargs):
        pytest.fail("The tokenizer should be validated before reading model weights")

    monkeypatch.setattr(torch, "load", unexpected_weights)
    with pytest.raises(checkpoint_manager.CheckpointError, match="tokenizer snapshot"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


def test_model_and_optimizer_reject_files_from_another_step(tmp_path):
    tokenizer = make_tokenizer()
    save(tmp_path, 1, tokenizer, optimizer={"test": 1})
    save(tmp_path, 2, tokenizer, optimizer={"test": 2})
    _, optimizer, _ = checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    assert optimizer == {"test": 1}
    shutil.copyfile(tmp_path / "optim_000002_rank0.pt", tmp_path / "optim_000001_rank0.pt")
    with pytest.raises(checkpoint_manager.CheckpointError, match="optimizer shard.*does not match"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    shutil.copyfile(tmp_path / "model_000002.pt", tmp_path / "model_000001.pt")
    with pytest.raises(checkpoint_manager.CheckpointError, match="model weights do not match"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


def test_incomplete_save_keeps_previous_step_discoverable_and_can_retry(tmp_path, monkeypatch):
    tokenizer = make_tokenizer()
    save(tmp_path, 1, tokenizer)
    real_replace = checkpoint_manager.os.replace

    def interrupted_replace(source, destination):
        if destination.name == "meta_000002.json":
            raise OSError("interrupted before publication")
        real_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_manager.os, "replace", interrupted_replace)
        with pytest.raises(checkpoint_manager.CheckpointError, match="interrupted before publication"):
            save(tmp_path, 2, tokenizer, optimizer={"test": 2})
    assert (tmp_path / "model_000002.pt").exists()
    assert checkpoint_manager.find_last_step(tmp_path) == 1
    save(tmp_path, 2, tokenizer, optimizer={"test": 2})
    assert checkpoint_manager.find_last_step(tmp_path) == 2
    with pytest.raises(checkpoint_manager.CheckpointError, match="already published"):
        save(tmp_path, 2, tokenizer)


def test_legacy_pickle_fingerprint_rejected_before_weights(tmp_path, monkeypatch):
    tokenizer = make_tokenizer()
    digest = hashlib.sha256(pickle.dumps(tokenizer.enc, protocol=4)).hexdigest()
    metadata = {"model_config": asdict(small_config(tokenizer)), "dataloader": {"tokenizer_sha256": digest}}
    write_legacy_checkpoint(tmp_path, 1, {"test_weight": torch.tensor(1)}, metadata)
    monkeypatch.setattr("nanochat.tokenizer.get_tokenizer", lambda: pytest.fail("loaded a standalone tokenizer"))
    monkeypatch.setattr(checkpoint_manager, "_read_torch", lambda *_: pytest.fail("loaded weights before tokenizer check"))
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match="unsupported checkpoint"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


def test_historical_pattern_rejected_before_publication(tmp_path):
    with pytest.raises(checkpoint_manager.CheckpointError, match="Unapproved tokenizer"):
        save(tmp_path, 1, make_tokenizer("regex"))
    assert not (tmp_path / "meta_000001.json").exists()


@pytest.mark.parametrize("missing", ["resid_lambdas", "x0_lambdas"])
@pytest.mark.parametrize("phase", ["train", "eval"])
def test_model_does_not_invent_missing_parameters(tmp_path, missing, phase):
    tokenizer = make_tokenizer()
    save(tmp_path, 1, tokenizer)
    model_path = tmp_path / "model_000001.pt"
    payload = torch.load(model_path, weights_only=True)
    del payload["model_state_dict"][missing]
    torch.save(payload, model_path)
    meta_path = tmp_path / "meta_000001.json"
    metadata = json.loads(meta_path.read_bytes())
    metadata["checkpoint_manifest"]["files"] = [checkpoint_manager._file_record(model_path)]
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(checkpoint_manager.CheckpointError, match=missing):
        checkpoint_manager.build_model(tmp_path, 1, torch.device("cpu"), phase, attention_backend="sdpa")


@pytest.mark.parametrize("version", [None, 1, True, 2.0, 3])
@pytest.mark.parametrize("reader", ["model", "optimizer", "selection", "resume", "export"])
def test_unsupported_format_rejected_before_deserialization(tmp_path, monkeypatch, version, reader):
    tokenizer = make_tokenizer()
    save(tmp_path, 1, tokenizer, optimizer={"step": 1})
    save(tmp_path, 2, tokenizer, optimizer={"step": 2})
    path = tmp_path / "meta_000002.json"
    meta = json.loads(path.read_text())
    if version is None:
        del meta["checkpoint_format_version"]
    else:
        meta["checkpoint_format_version"] = version
    path.write_text(json.dumps(meta))
    before = {file.relative_to(tmp_path): file.read_bytes()
              for file in tmp_path.rglob("*") if file.is_file()}
    monkeypatch.setattr(checkpoint_manager, "_read_torch", lambda *a, **kw: pytest.fail("loaded weights"))
    calls = {
        "model": lambda: checkpoint_manager.load_checkpoint(tmp_path, 2, "cpu"),
        "optimizer": lambda: checkpoint_manager.load_optimizer_checkpoint(tmp_path, 2, "cpu"),
        "selection": lambda: checkpoint_manager.find_last_step(tmp_path),
        "resume": lambda: checkpoint_manager.find_last_step(tmp_path, purpose="resume"),
        "export": lambda: checkpoint_manager.read_checkpoint_summary_data(tmp_path, 2),
    }
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match="unsupported checkpoint"):
        calls[reader]()
    assert {file.relative_to(tmp_path): file.read_bytes()
            for file in tmp_path.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("damage,expected", [
    ("flipped_model", "model weights do not match"),
    ("truncated_model", "model weights do not match"),
    ("missing_model", "cannot verify model"),
    ("missing_manifest", "missing or invalid v2 checkpoint manifest"),
    ("bad_manifest_hash", "model weights do not match"),
])
def test_v2_rejects_content_and_manifest_damage_before_deserialization(tmp_path, monkeypatch, damage, expected):
    save(tmp_path, 1, make_tokenizer())
    meta_path = tmp_path / "meta_000001.json"
    model_path = tmp_path / "model_000001.pt"
    if damage == "flipped_model":
        contents = bytearray(model_path.read_bytes())
        contents[-1] ^= 1
        model_path.write_bytes(contents)
    elif damage == "truncated_model":
        model_path.write_bytes(model_path.read_bytes()[:-1])
    elif damage == "missing_model":
        model_path.unlink()
    else:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if damage == "missing_manifest":
            del metadata["checkpoint_manifest"]
        else:
            metadata["checkpoint_manifest"]["files"][0]["sha256"] = "0" * 64
        meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    monkeypatch.setattr(checkpoint_manager, "_read_torch", lambda *args: pytest.fail("corrupt files must be rejected before torch.load"))
    with pytest.raises(checkpoint_manager.CheckpointError, match=expected):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


@pytest.mark.parametrize("damage,expected", [
    ("parent_path", "unsafe.*path"),
    ("nested_path", "unsafe.*path"),
    ("absolute_path", "unsafe.*path"),
    ("duplicate_path", "duplicate.*path"),
    ("missing_rank", "rank set"),
    ("symbolic_link", "symbolic link"),
])
def test_v2_manifest_rejects_unsafe_inventory(tmp_path, damage, expected):
    save(tmp_path, 1, make_tokenizer(), optimizer={"test": 1})
    meta_path = tmp_path / "meta_000001.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    files = metadata["checkpoint_manifest"]["files"]
    if damage == "parent_path":
        files[0]["path"] = "../outside.pt"
    elif damage == "nested_path":
        files[0]["path"] = "subdir/model_000001.pt"
    elif damage == "absolute_path":
        files[0]["path"] = "/tmp/outside.pt"
    elif damage == "duplicate_path":
        files.append(dict(files[0]))
    elif damage == "missing_rank":
        files.pop()
    else:
        model = tmp_path / "model_000001.pt"
        backup = tmp_path / "backup.pt"
        model.rename(backup)
        os.symlink(backup, model)
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(checkpoint_manager.CheckpointError, match=expected):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


def test_sft_packer_binding_covers_peer_ranks_and_normalizes_json_keys():
    packers = [{"rank": rank, "packer": {"cursor": 5, "buffer": [[0, 1, [7], [1], [0]]],
                                        "read_counts": {2: 1, 10: 3}, "packed_counts": {10: 2, 2: 1}}}
               for rank in range(2)]
    metadata = {"sft_resume": {"rank_states": packers}}
    digest = checkpoint_manager._sft_packers_sha256(metadata)
    assert digest == checkpoint_manager._sft_packers_sha256(json.loads(json.dumps(metadata)))
    assert list(packers[0]["packer"]["read_counts"]) == [2, 10]
    packers[1]["packer"]["buffer"][0][3][0] = 0
    assert digest != checkpoint_manager._sft_packers_sha256(metadata)


def test_sft_legacy_v2_without_replay_binding_cannot_resume(tmp_path):
    tokenizer = make_tokenizer()
    meta = {"model_config": asdict(small_config(tokenizer)), **sft_resume_metadata(tokenizer, 1, "b" * 32)}
    checkpoint_manager.save_checkpoint(tmp_path, 1, checkpoint_weights_fixture(tokenizer), optimizer_fixture(),
                                       meta, tokenizer=tokenizer)
    model_path = tmp_path / "model_000001.pt"
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    del payload["sft_packers_sha256"]
    torch.save(payload, model_path)
    path = tmp_path / "meta_000001.json"
    saved = json.loads(path.read_bytes())
    entry = next(row for row in saved["checkpoint_manifest"]["files"] if row["path"] == model_path.name)
    entry.update(checkpoint_manager._file_record(model_path))
    path.write_text(json.dumps(saved))
    with pytest.raises(checkpoint_manager.CheckpointError, match="SFT packer replay SHA-256"):
        checkpoint_manager.find_last_step(tmp_path, purpose="resume")
    with pytest.raises(checkpoint_manager.CheckpointError, match="SFT packer replay SHA-256"):
        checkpoint_manager.load_optimizer_checkpoint(tmp_path, 1, "cpu")


def test_v2_selector_distinguishes_model_use_and_exact_resume(tmp_path):
    tokenizer = make_tokenizer()
    for step in (1, 2):
        checkpoint_manager.save_checkpoint(
            tmp_path, step, checkpoint_weights_fixture(tokenizer, step), optimizer_fixture(step=step),
            {"model_config": asdict(small_config(tokenizer)), **base_resume_metadata()},
            tokenizer=tokenizer,
        )
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 2
    (tmp_path / "optim_000002_rank0.pt").write_bytes(b"corrupt")
    assert checkpoint_manager.find_last_step(tmp_path, purpose="model") == 2
    step, rejected = checkpoint_manager.find_last_step(tmp_path, purpose="resume", return_details=True)
    assert step == 1 and [item["step"] for item in rejected] == [2]
    with pytest.raises(checkpoint_manager.CheckpointError, match="optimizer shard.*does not match"):
        checkpoint_manager.load_optimizer_checkpoint(tmp_path, 2, "cpu")
    (tmp_path / "model_000002.pt").write_bytes(b"corrupt")
    assert checkpoint_manager.find_last_step(tmp_path, purpose="model") == 1
    with pytest.raises(checkpoint_manager.CheckpointError, match="model weights do not match"):
        checkpoint_manager.load_checkpoint(tmp_path, 2, "cpu")


def test_v1_with_matching_weight_and_optimizer_versions_is_rejected(tmp_path):
    save(tmp_path, 1, make_tokenizer(), optimizer={"test": 1})
    meta_path = tmp_path / "meta_000001.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["checkpoint_format_version"] = 1
    del metadata["checkpoint_manifest"]
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    for name in ("model_000001.pt", "optim_000001_rank0.pt"):
        path = tmp_path / name
        envelope = torch.load(path, map_location="cpu", weights_only=True)
        envelope["checkpoint_format_version"] = 1
        torch.save(envelope, path)
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match="unsupported checkpoint"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)


def test_v2_manifest_failure_cannot_be_downgraded_to_v1(tmp_path):
    save(tmp_path, 1, make_tokenizer())
    meta_path = tmp_path / "meta_000001.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["checkpoint_format_version"] = 1
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(checkpoint_manager.CheckpointError, match="unsupported checkpoint metadata version 1"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


def test_evaluation_loads_only_the_requested_checkpoint(tmp_path):
    tokenizer = make_tokenizer()
    checkpoint_dir = tmp_path / "d1"
    weights = GPT(small_config(tokenizer)).state_dict()
    save(checkpoint_dir, 1, tokenizer, weights=weights)
    save(checkpoint_dir, 2, tokenizer, weights=weights)
    (checkpoint_dir / "model_000002.pt").write_bytes(b"broken")

    with pytest.raises(checkpoint_manager.CheckpointError, match="0 evaluate checkpoints"):
        checkpoint_manager.load_model_from_dir(tmp_path, torch.device("cpu"), "eval", model_tag="d1")
    with pytest.raises(checkpoint_manager.CheckpointError, match="d1 step 2"):
        checkpoint_manager.load_model_from_dir(tmp_path, torch.device("cpu"), "eval", model_tag="d1", step=2)
    _, _, metadata = checkpoint_manager.load_model_from_dir(tmp_path, torch.device("cpu"), "eval", model_tag="d1", step=1)
    selection = metadata["checkpoint_selection"]
    assert metadata["step"] == selection["selected_step"] == 1
    assert selection["purpose"] == "evaluate"


def test_automatic_selection_does_not_hide_configuration_incompatibility(tmp_path):
    tokenizer = make_tokenizer()
    checkpoint_dir = tmp_path / "d1"
    save(checkpoint_dir, 1, tokenizer)
    save(checkpoint_dir, 2, tokenizer)
    meta_path = checkpoint_dir / "meta_000002.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["model_config"]["vocab_size"] += 1
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match="model config SHA-256 mismatch"):
        checkpoint_manager.find_last_step(checkpoint_dir)
    with pytest.raises(checkpoint_manager.CheckpointError, match="model config SHA-256 mismatch"):
        checkpoint_manager.load_model_from_dir(tmp_path, torch.device("cpu"), "eval", model_tag="d1", step=2)


@pytest.mark.parametrize("link_target", ["directory", "snapshot"])
def test_tokenizer_symlinks_are_rejected_on_save_and_load(tmp_path, link_target):
    tokenizer = make_tokenizer()
    save(tmp_path, 1, tokenizer)
    tokenizer_dir = tmp_path / "tokenizers"
    snapshot = tokenizer_dir / f"{checkpoint_manager.tokenizer_sha256(tokenizer)}.json"
    if link_target == "directory":
        backup = tmp_path / "snapshot_backup"
        tokenizer_dir.rename(backup)
        os.symlink(backup, tokenizer_dir)
    else:
        backup = tokenizer_dir / "backup.json"
        snapshot.rename(backup)
        os.symlink(backup, snapshot)
    with pytest.raises(checkpoint_manager.CheckpointError, match="symbolic link"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")
    with pytest.raises(checkpoint_manager.CheckpointError, match="symbolic link"):
        save(tmp_path, 2, tokenizer)
    assert not (tmp_path / "meta_000002.json").exists()


def test_checkpoint_disk_preflight_rejects_before_writing_step_files(tmp_path, monkeypatch):
    def reject(path, estimated_bytes, **kwargs):
        assert path == tmp_path.resolve()
        assert estimated_bytes > 0
        raise OSError("simulated insufficient disk space")

    monkeypatch.setattr(checkpoint_manager, "check_free_space", reject)
    with pytest.raises(checkpoint_manager.CheckpointError, match="disk preflight failed.*insufficient disk space"):
        save(tmp_path, 1, make_tokenizer(), optimizer={"step": 1})
    assert not list(tmp_path.glob("model_*.pt"))
    assert not list(tmp_path.glob("optim_*.pt"))
    assert not list(tmp_path.glob("meta_*.json"))


def test_retention_plan_keeps_labels_downstream_sources_and_recent_steps(tmp_path):
    from test_checkpoint_selection import publish_base

    run_root = tmp_path / "run"
    directory = run_root / "base_checkpoints" / "small"
    tokenizer = make_tokenizer()
    for step in (1, 2, 3):
        checkpoint_manager.save_checkpoint(
            directory, step, checkpoint_weights_fixture(tokenizer, step), optimizer_fixture(step=step),
            {"model_config": asdict(small_config(tokenizer)), **base_resume_metadata()},
            tokenizer=tokenizer,
        )
    metric = {"name": "val_bpb", "value": 1.0, "direction": "min",
              "protocol": {"split": "dev", "version": 1}}
    checkpoint_manager.publish_checkpoint_labels(directory, 1, best_metric=metric)
    publish_base(directory, 4, tokenizer, optimizer=optimizer_fixture(step=4))
    first = json.loads((directory / "meta_000002.json").read_text(encoding="utf-8"))
    downstream = run_root / "chatsft_checkpoints" / "small"
    downstream.mkdir(parents=True)
    (downstream / "meta_000001.json").write_text(
        json.dumps({"source_checkpoint_id": first["checkpoint_id"]}), encoding="utf-8",
    )
    before = sorted(path.relative_to(run_root) for path in run_root.rglob("*"))
    plan = plan_checkpoint_retention(
        directory, run_root=run_root, keep_recent=1, future_versions=2,
    )
    after = sorted(path.relative_to(run_root) for path in run_root.rglob("*"))
    assert before == after and plan["dry_run"] is True
    assert {row["step"] for row in plan["entries"] if row["eligible_for_manual_cleanup"]} == {3}
    assert plan["future_bytes"] == 2 * plan["estimated_version_bytes"]
    assert plan["eligible_bytes"] == plan["entries"][2]["bytes"]


def test_campaign_sft_retention_keeps_base_provenance(tmp_path):
    from nanochat.campaign import Campaign
    from test_checkpoint_selection import write_manifest

    tokenizer = make_tokenizer()
    digest = "a" * 64
    campaign = Campaign(tmp_path / "run")
    with campaign.locked():
        manifest = campaign.open(
            mode="fresh", model_tag="small", base_steps=1, sft_steps=5,
            settings_sha256=digest, dataset_sha256=digest,
            tokenizer_sha256=checkpoint_manager.tokenizer_sha256(tokenizer),
        )
        common = {
            "model_config": asdict(small_config(tokenizer)),
            "run_identity": {"run_id": manifest["run_id"], "attempt_id": "b" * 32},
            "campaign_dataset_sha256": digest,
        }

        def save_step(directory, step, metadata):
            checkpoint_manager.save_checkpoint(
                directory, step, checkpoint_weights_fixture(tokenizer, step), optimizer_fixture(step=step),
                {**common, **metadata}, tokenizer=tokenizer,
            )
            return json.loads((directory / f"meta_{step:06d}.json").read_text(encoding="utf-8"))["checkpoint_id"]

        base_dir = campaign.root / "base_checkpoints" / "small"
        sft_dir = campaign.root / "chatsft_checkpoints" / "small"
        base = base_resume_metadata(total=1)
        base["user_config"]["eval_every"] = 1
        validation = {"bpb": 1.1, "scored_bytes": 30}
        base["loop_state"]["min_val_bpb"] = validation["bpb"]
        base_id = save_step(base_dir, 1, {
            **base,
            "optimization_run": {"status": "complete", "updates_complete": True, "terminal_work_complete": True,
                                 "final_evaluation_complete": True},
            "val_bpb": validation["bpb"], "validation_details": validation,
            "terminal_evaluation": {"results": {"validation": validation}},
            "training_data_identity": {"isolation": {"complete": True, "passed": True}},
        })
        saved = json.loads((base_dir / "meta_000001.json").read_text(encoding="utf-8"))
        write_manifest(base_dir, "base", saved, steps=1, data={"validation": saved["validation_data_fingerprint"]})
        checkpoint_manager.publish_checkpoint_labels(base_dir, 1, final=True, require_optimizer=True)
        source_id = base_id
        for step in (1, 2, 3, 4):
            sft_id = save_step(sft_dir, step, {
                **sft_resume_metadata(tokenizer, step, base_id),
                "source_checkpoint_id": source_id,
            })
            if step == 1:
                source_id = sft_id
        checkpoint_manager.publish_checkpoint_labels(sft_dir, 4)
        _, before = campaign.reconcile()

        plan = plan_checkpoint_retention(sft_dir, run_root=campaign.root, keep_recent=2)
        assert "sft_base_source" in plan["entries"][0]["retained_reasons"]
        assert [row["step"] for row in plan["entries"] if row["eligible_for_manual_cleanup"]] == [2]
        for name in ("meta_000002.json", "model_000002.pt", "optim_000002_rank0.pt"):
            (sft_dir / name).unlink()

        _, after = campaign.reconcile()
        assert after["checkpoint_id"] == before["checkpoint_id"] == sft_id
        assert campaign.manifest["stages"]["sft"]["status"] == "resumable"


def test_misassigned_rank_data_state_is_not_selected_for_resume(tmp_path):
    tokenizer = make_tokenizer()
    for step in (1, 2):
        checkpoint_manager.save_checkpoint(
            tmp_path, step, checkpoint_weights_fixture(tokenizer, step), optimizer_fixture(step=step),
            {"model_config": asdict(small_config(tokenizer)), **base_resume_metadata()},
            tokenizer=tokenizer,
        )
    meta_path = tmp_path / "meta_000002.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["dataloader"]["states"][0]["config"]["rank"] = 1
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    with pytest.raises(checkpoint_manager.CheckpointError, match="data state does not match optimizer rank set"):
        checkpoint_manager.load_optimizer_checkpoint(tmp_path, 2, "cpu")

def test_budget_resume_can_recover_periodic_best_after_label_failure(tmp_path):
    original, args = _interrupted_terminal_checkpoint(tmp_path, terminal_step=3, status="budget_stopped")
    metric = {"name": "val_bpb", "direction": "min", "value": 1.0, "protocol": {"eval_steps": 1}}
    args.update(terminal=False, final_evaluation_complete=False, best_validation_metric=metric)
    checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, **args)
    path = tmp_path / "meta_000002.json"
    committed = path.read_bytes()
    restored = json.loads(committed)
    assert restored["optimization_run"]["status"] == "in_progress"
    assert not restored["optimization_run"]["terminal_work_complete"]
    assert not restored["optimization_run"]["eligible_for_full_schedule_ranking"]
    assert restored["dataloader"] == original["dataloader"]
    assert restored["loop_state"]["min_val_bpb"] == 1.0
    checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, **args)
    assert path.read_bytes() == committed
    labels = checkpoint_manager.publish_checkpoint_labels(
        tmp_path, 2, best_metric=restored["best_validation_metric"])
    assert labels["best"]["checkpoint_id"] == original["checkpoint_id"]
    assert "final" not in labels


def test_replayed_validation_commits_monitor_and_rng_together(tmp_path):
    from nanochat.training_ops.health import TrainingHealth

    model = GPT(small_config(make_tokenizer()))
    policy = dict(enabled=True, auto_lr=True, plateau_patience=1, plateau_decay=0.5)
    health = TrainingHealth(model, None, policy)
    health.validation(0, {"bpb": 2.0})
    for step in (1, 2):
        health.begin(step)
        health.commit(step, 1.0, step_seconds=1, valid_targets=8)
    original, args = _interrupted_terminal_checkpoint(tmp_path, terminal_step=4, monitor_state=health.state_dict())
    args.update(terminal=False, final_evaluation_complete=False)
    args["evaluation"].update(val_bpb=3.0, validation_details={"bpb": 3.0})
    args["loop_updates"]["min_val_bpb"] = 2.0
    health.validation(2, {"bpb": 3.0})
    path = tmp_path / "meta_000002.json"
    before = path.read_bytes()
    for invalid in (None, {**health.state_dict(), "lr_factor": 1.0}):
        with pytest.raises(checkpoint_manager.CheckpointError, match="monitor_state"):
            checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, monitor_state=invalid, **args)
        assert path.read_bytes() == before
    checkpoint_manager.finalize_base_checkpoint(tmp_path, 2, monitor_state=health.state_dict(), **args)
    saved = json.loads(path.read_text())
    assert saved["checkpoint_id"] == original["checkpoint_id"]
    assert saved["monitor_state"]["reductions"] == 1
    assert saved["monitor_state"]["last_validation"] == 2
    assert TrainingHealth(model, None, policy, step=2, state=saved["monitor_state"]).lr_factor == 0.5


def test_unvalidated_base_uses_null_and_old_nonfinite_metadata_is_rejected(tmp_path):
    tokenizer = make_tokenizer()
    base = tmp_path / "base_checkpoints" / "small"
    other = tmp_path / "base_checkpoints" / "other"
    for directory in (base, other):
        checkpoint_manager.save_checkpoint(
            directory, 1, checkpoint_weights_fixture(tokenizer), optimizer_fixture(),
            {"model_config": asdict(small_config(tokenizer)), **base_resume_metadata()}, tokenizer=tokenizer,
        )
    path = base / "meta_000001.json"
    metadata = json.loads(path.read_text(), parse_constant=pytest.fail)
    assert metadata["loop_state"]["min_val_bpb"] is None
    assert checkpoint_manager.load_checkpoint(base, 1, "cpu")[2]["loop_state"]["min_val_bpb"] is None
    assert plan_checkpoint_retention(other, run_root=tmp_path)["last_healthy_step"] == 1
    metadata["loop_state"]["min_val_bpb"] = float("inf")
    path.write_text(json.dumps(metadata))
    legacy = path.read_bytes()
    with pytest.raises(checkpoint_manager.CheckpointError, match="cannot read checkpoint metadata"):
        checkpoint_manager.load_checkpoint(base, 1, "cpu")
    with pytest.raises(checkpoint_manager.CheckpointError, match="retention reference"):
        plan_checkpoint_retention(other, run_root=tmp_path)
    assert path.read_bytes() == legacy
    metadata["loop_state"]["min_val_bpb"] = None
    metadata["loop_state"]["smooth_train_loss"] = float("inf")
    path.write_text(json.dumps(metadata))
    with pytest.raises(checkpoint_manager.CheckpointError, match="retention reference"):
        plan_checkpoint_retention(other, run_root=tmp_path)


@pytest.mark.parametrize("stage,damage", [
    ("base", "loop_state"), ("base", "training_schedule"), ("base", "cursor"),
    ("base", "warmup_steps"), ("base", "warmdown_ratio"), ("base", "final_lr_frac"),
    ("base", "old_lr_policy"),
    ("base", "scaler"), ("base", "optimizer"), ("sft", "scaler"), ("sft", "rng"),
    ("sft", "packer"), ("sft", "rng_lineage_verified"), ("sft", "optimizer_groups"),
    ("sft", "unknown_policy"), ("sft", "wrong_horizon"), ("sft", "missing_admission"),
    ("sft", "old_lr_policy"), ("sft", "bad_lr_budget"),
])
def test_resume_selector_rejects_incomplete_state_without_discarding_model(tmp_path, stage, damage):
    tokenizer = make_tokenizer()
    for step in (1, 2):
        state = base_resume_metadata() if stage == "base" else sft_resume_metadata(tokenizer, step, "b" * 32)
        optimizer = optimizer_fixture()
        if damage == "optimizer" and step == 2:
            del optimizer["state"]
        checkpoint_manager.save_checkpoint(
            tmp_path, step, checkpoint_weights_fixture(tokenizer), optimizer,
            {"model_config": asdict(small_config(tokenizer)), **state}, tokenizer=tokenizer,
        )
    path = tmp_path / "meta_000002.json"
    saved = json.loads(path.read_text())
    if damage == "scaler":
        if stage == "sft":
            saved["sft_resume"]["scaler_state"] = {"scale": 128.0}
        else:
            saved["amp_scaler"] = {"scale": 128.0}
    elif damage == "old_lr_policy":
        if stage == "base":
            saved["training_schedule"].pop("lr_policy")
        else:
            saved["sft_resume"]["config"].pop("lr_policy")
    elif damage == "bad_lr_budget":
        saved["sft_resume"]["lr_total_steps"] = 1
    elif damage == "unknown_policy":
        saved["sft_resume"]["config"]["data_budget_policy"] = "unsupported-v9"
    elif damage == "wrong_horizon":
        saved["sft_resume"]["config"]["num_iterations"] = -1
    elif damage == "missing_admission":
        from scripts.sft_admission import ADMITTED_DATA_POLICY
        saved["sft_resume"]["config"].update(data_budget_policy=ADMITTED_DATA_POLICY, num_iterations=-1)
    elif damage in ("warmup_steps", "warmdown_ratio", "final_lr_frac"):
        # Both copies are independently valid but disagree about future updates.
        saved["user_config"][damage] = 1 if damage == "warmup_steps" else 0.25
    elif damage == "cursor":
        del saved["dataloader"]["states"][0]["cursor"]
    elif damage in ("rng", "packer"):
        saved["sft_resume"]["rank_states"][0][damage] = {}
    elif damage != "optimizer":
        del (saved if stage == "base" else saved["sft_resume"])[damage]
    path.write_text(json.dumps(saved))
    step, rejected = checkpoint_manager.find_last_step(tmp_path, purpose="resume", return_details=True)
    assert step == 1 and [row["step"] for row in rejected] == [2]
    assert checkpoint_manager.find_last_step(tmp_path, purpose="model") == 2


@pytest.mark.parametrize("recompute, compatible", [("off", True), ("block", False)])
def test_historical_execution_preserves_weight_loading_and_checks_exact_resume(tmp_path, recompute, compatible):
    from nanochat.checkpoint_execution import EXECUTION_VERSION_FIELD, TRAINING_EXECUTION_VERSION

    tokenizer = make_tokenizer()
    metadata = {"model_config": asdict(small_config(tokenizer)), **base_resume_metadata()}
    checkpoint_manager.save_checkpoint(tmp_path, 1, checkpoint_weights_fixture(tokenizer), optimizer_fixture(),
                                       metadata, tokenizer=tokenizer)
    model_file = tmp_path / "model_000001.pt"
    payload = torch.load(model_file, map_location="cpu", weights_only=True)
    assert payload.pop(EXECUTION_VERSION_FIELD) == TRAINING_EXECUTION_VERSION
    torch.save(payload, model_file)
    meta_file = tmp_path / "meta_000001.json"
    archived = json.loads(meta_file.read_bytes())
    assert archived.pop(EXECUTION_VERSION_FIELD) == TRAINING_EXECUTION_VERSION
    archived["user_config"]["recompute"] = recompute
    entry = next(row for row in archived["checkpoint_manifest"]["files"] if row["path"] == model_file.name)
    entry.update(checkpoint_manager._file_record(model_file))
    meta_file.write_text(json.dumps(archived))

    weights, _, read = checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")
    assert weights
    assert read["user_config"]["recompute"] == recompute
    if compatible:
        assert checkpoint_manager.load_optimizer_checkpoint(tmp_path, 1, "cpu", exact_resume=True)
        assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    else:
        with pytest.raises(checkpoint_manager.CheckpointError, match="retired execution option recompute"):
            checkpoint_manager.load_optimizer_checkpoint(tmp_path, 1, "cpu", exact_resume=True)
        with pytest.raises(checkpoint_manager.CheckpointError, match="retired execution option recompute"):
            checkpoint_manager.find_last_step(tmp_path, purpose="resume")
