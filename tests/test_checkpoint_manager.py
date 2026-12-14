from dataclasses import asdict
import hashlib
import json
import os
import pickle
import shutil
from types import SimpleNamespace

import pytest
import tiktoken
import torch

from nanochat import checkpoint_manager
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN


def write_legacy_checkpoint(directory, step, weights, metadata):
    torch.save(weights, directory / f"model_{step:06d}.pt")
    (directory / f"meta_{step:06d}.json").write_text(json.dumps(metadata), encoding="utf-8")


def make_tokenizer(change=None):
    ranks = {bytes([byte]): byte for byte in range(256)}
    ranks.update({b"aa": 256, b"bb": 257})
    specials = {name: len(ranks) + index for index, name in enumerate(SPECIAL_TOKENS)}
    pattern = SPLIT_PATTERN
    if change == "rank":
        ranks[b"aa"], ranks[b"bb"] = ranks[b"bb"], ranks[b"aa"]
    if change == "regex":
        pattern = r"(?s).+"
    if change == "special":
        start, end = "<|user_start|>", "<|user_end|>"
        specials[start], specials[end] = specials[end], specials[start]
    bos_token = "<|user_start|>" if change == "bos" else "<|bos|>"
    return RustBPETokenizer(tiktoken.Encoding("test", pat_str=pattern, mergeable_ranks=ranks,
                                              special_tokens=specials), bos_token)


def small_config(tokenizer):
    return GPTConfig(sequence_len=8, vocab_size=tokenizer.get_vocab_size(), n_layer=1, n_head=1,
                     n_kv_head=1, n_embd=32, window_pattern="L")


def save(directory, step, tokenizer, *, optimizer=None, weights=None):
    metadata = {"model_config": asdict(small_config(tokenizer))}
    if weights is None:
        weights = {"test_weight": torch.tensor(step)}
    checkpoint_manager.save_checkpoint(directory, step, weights, optimizer, metadata, tokenizer=tokenizer)


def test_checkpoint_labels_share_verified_steps_without_removing_history(tmp_path):
    tokenizer = make_tokenizer()
    metric = {"name": "val_bpb", "value": 1.0, "direction": "min",
              "protocol": {"split": "dev", "version": 1}}
    save(tmp_path, 1, tokenizer)
    labels = checkpoint_manager.publish_checkpoint_labels(
        tmp_path, 1, best_metric=metric, require_optimizer=False,
    )
    assert labels["latest"]["step"] == labels["best"]["step"] == 1
    save(tmp_path, 2, tokenizer)
    labels = checkpoint_manager.publish_checkpoint_labels(
        tmp_path, 2, final=True, require_optimizer=False,
    )
    assert labels["latest"]["step"] == labels["final"]["step"] == 2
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


@pytest.mark.parametrize("device_type", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_build_model_assigns_legacy_checkpoint_without_initializing_weights(tmp_path, monkeypatch, device_type):
    config = GPTConfig(sequence_len=8, vocab_size=64, n_layer=1, n_head=1, n_kv_head=1, n_embd=32, window_pattern="L")
    with torch.device(device_type):
        reference = GPT(config)
        rotary_reference = (reference if device_type != "cpu" else GPT(
            GPTConfig(**(asdict(config) | {"compute_dtype": "float32"}))
        ))
    device = reference.get_device()
    weights = reference.state_dict()
    weights.pop("resid_lambdas")
    weights.pop("x0_lambdas")
    weights["transformer.wte.weight"] = weights["transformer.wte.weight"].bfloat16()
    legacy_weights = {f"_orig_mod.{key}": value for key, value in weights.items()}
    legacy_config = asdict(config)
    legacy_config.pop("window_pattern")
    legacy_config.pop("backout_mode")
    write_legacy_checkpoint(tmp_path, 1, legacy_weights, {"model_config": legacy_config})
    tokenizer = SimpleNamespace(get_vocab_size=lambda: config.vocab_size)
    monkeypatch.setattr(checkpoint_manager, "get_tokenizer", lambda: tokenizer)

    def unexpected_initialization(*args, **kwargs):
        pytest.fail("Loading a checkpoint must not allocate or initialize fresh model weights")

    monkeypatch.setattr(GPT, "to_empty", unexpected_initialization)
    monkeypatch.setattr(GPT, "init_weights", unexpected_initialization)
    with pytest.raises(checkpoint_manager.CheckpointError, match="no tokenizer fingerprint"):
        checkpoint_manager.build_model(tmp_path, 1, device, phase="eval", attention_backend="sdpa")
    model, _, meta = checkpoint_manager.build_model(
        tmp_path, 1, device, phase="eval", attention_backend="sdpa",
        allow_unverified_tokenizer=True,
    )

    assert meta["tokenizer_verified"] is False
    assert not model.training
    assert model.config.window_pattern == "L"
    assert model.config.backout_mode == "legacy"
    assert model.backout_layer == 0
    embedding = weights["transformer.wte.weight"]
    torch.testing.assert_close(model.transformer.wte.weight, embedding.float() if device_type == "cpu" else embedding)
    torch.testing.assert_close(model.resid_lambdas, torch.ones_like(reference.resid_lambdas))
    torch.testing.assert_close(model.x0_lambdas, torch.zeros_like(reference.x0_lambdas))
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

    monkeypatch.setattr(checkpoint_manager, "get_tokenizer", unexpected_global_tokenizer)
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
    other = make_tokenizer(change)
    assert tokenizer.get_vocab_size() == other.get_vocab_size()
    save(tmp_path, 1, tokenizer)
    meta_path = tmp_path / "meta_000001.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    digest = checkpoint_manager.tokenizer_sha256(other)
    (tmp_path / "tokenizers" / f"{digest}.json").write_bytes(other.to_snapshot_bytes())
    meta["tokenizer"]["sha256"] = digest
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(checkpoint_manager.CheckpointError, match="model tokenizer SHA-256 mismatch"):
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
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", allow_unverified_tokenizer=True)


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


def test_legacy_pickle_fingerprint_needs_migration_before_weights(tmp_path, monkeypatch):
    tokenizer = make_tokenizer()
    digest = hashlib.sha256(pickle.dumps(tokenizer.enc, protocol=4)).hexdigest()
    metadata = {"model_config": asdict(small_config(tokenizer)), "dataloader": {"tokenizer_sha256": digest}}
    write_legacy_checkpoint(tmp_path, 1, {"test_weight": torch.tensor(1)}, metadata)
    monkeypatch.setattr(checkpoint_manager, "get_tokenizer", lambda: pytest.fail("loaded a standalone tokenizer"))
    monkeypatch.setattr(checkpoint_manager, "_read_torch", lambda *_: pytest.fail("loaded weights before tokenizer check"))
    with pytest.raises(checkpoint_manager.CheckpointError, match="trust-local-pickle"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", allow_unverified_tokenizer=True)


def test_historical_pattern_requires_matching_weight_binding(tmp_path, monkeypatch):
    tokenizer = make_tokenizer("regex")
    save(tmp_path, 1, tokenizer)
    _, _, _, restored = checkpoint_manager.load_checkpoint_with_tokenizer(tmp_path, 1, "cpu")
    assert restored.to_snapshot_bytes() == tokenizer.to_snapshot_bytes()
    read_torch = checkpoint_manager._read_torch

    def read_mismatched_weights(*args, **kwargs):
        payload = read_torch(*args, **kwargs)
        return {**payload, "tokenizer_sha256": "f" * 64}

    monkeypatch.setattr(checkpoint_manager, "_read_torch", read_mismatched_weights)
    monkeypatch.setattr(tiktoken, "Encoding", lambda *_args, **_kwargs: pytest.fail("constructed unbound regex"))
    with pytest.raises(checkpoint_manager.CheckpointError, match="model tokenizer SHA-256 mismatch"):
        checkpoint_manager.load_checkpoint_with_tokenizer(tmp_path, 1, "cpu")


def test_migration_validates_legacy_fingerprint_and_carries_optimizer_shards(tmp_path):
    source = tmp_path / "legacy"
    source.mkdir()
    tokenizer = make_tokenizer()
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save(tokenizer_dir)
    (tokenizer_dir / "tokenizer.pkl").write_bytes(pickle.dumps(tokenizer.enc, protocol=4))
    other_dir = tmp_path / "other-tokenizer"
    other_dir.mkdir()
    (other_dir / "tokenizer.pkl").write_bytes(pickle.dumps(make_tokenizer("rank").enc, protocol=4))
    digest = hashlib.sha256(pickle.dumps(tokenizer.enc, protocol=4)).hexdigest()
    metadata = {
        "model_config": asdict(small_config(tokenizer)),
        "dataloader": {"tokenizer_sha256": digest, "states": [{}, {}]},
    }
    write_legacy_checkpoint(source, 1, {"test_weight": torch.tensor(1)}, metadata)
    for rank in range(2):
        torch.save({"state": torch.tensor(rank)}, source / f"optim_000001_rank{rank}.pt")

    target = tmp_path / "bound"
    with pytest.raises(checkpoint_manager.CheckpointError, match="trust-local-pickle"):
        checkpoint_manager.migrate_legacy_checkpoint(source, 1, target, tokenizer_dir=tokenizer_dir)
    with pytest.raises(checkpoint_manager.CheckpointError, match="legacy tokenizer SHA-256 mismatch"):
        checkpoint_manager.migrate_legacy_checkpoint(
            source, 1, target, tokenizer_dir=other_dir, trust_local_pickle=True,
        )
    checkpoint_manager.migrate_legacy_checkpoint(source, 1, target, tokenizer_dir=tokenizer_dir, trust_local_pickle=True)
    weights, _, bound_metadata, restored = checkpoint_manager.load_checkpoint_with_tokenizer(target, 1, "cpu")
    assert weights["test_weight"].item() == 1
    assert bound_metadata["tokenizer_verified"] is True
    assert bound_metadata["tokenizer_migration"] == "legacy_sha256"
    assert restored.to_snapshot_bytes() == tokenizer.to_snapshot_bytes()
    assert bound_metadata["optimizer_ranks"] == [0, 1]
    for rank in range(2):
        assert checkpoint_manager.load_optimizer_checkpoint(target, 1, "cpu", rank)["state"].item() == rank
    assert json.loads((source / "meta_000001.json").read_text(encoding="utf-8")) == metadata

    with pytest.raises(checkpoint_manager.CheckpointError, match="target step already exists"):
        checkpoint_manager.migrate_legacy_checkpoint(source, 1, target, tokenizer_dir=tokenizer_dir, trust_local_pickle=True)


def test_migration_requires_trusted_original_for_model_only_legacy_step(tmp_path):
    source = tmp_path / "legacy"
    source.mkdir()
    tokenizer = make_tokenizer()
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save(tokenizer_dir)
    metadata = {"model_config": asdict(small_config(tokenizer)), "dataloader": {"states": [{}]}}
    write_legacy_checkpoint(source, 1, {"test_weight": torch.tensor(1)}, metadata)
    target = tmp_path / "bound"

    with pytest.raises(checkpoint_manager.CheckpointError, match="requires a different target"):
        checkpoint_manager.migrate_legacy_checkpoint(source, 1, source)
    with pytest.raises(checkpoint_manager.CheckpointError, match="--trust-legacy-tokenizer"):
        checkpoint_manager.migrate_legacy_checkpoint(source, 1, target, tokenizer_dir=tokenizer_dir)
    with pytest.raises(checkpoint_manager.CheckpointError, match="optimizer shards are incomplete"):
        checkpoint_manager.migrate_legacy_checkpoint(
            source, 1, target, tokenizer_dir=tokenizer_dir, trust_legacy_tokenizer=True,
        )

    checkpoint_manager.migrate_legacy_checkpoint(
        source, 1, target, tokenizer_dir=tokenizer_dir, trust_legacy_tokenizer=True, model_only=True,
    )
    bound_metadata = checkpoint_manager.load_checkpoint(target, 1, "cpu")[2]
    assert bound_metadata["optimizer_ranks"] == []
    assert bound_metadata["tokenizer_migration"] == "operator_confirmed_original"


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


def test_v2_selector_distinguishes_model_use_and_exact_resume(tmp_path):
    tokenizer = make_tokenizer()
    for step in (1, 2):
        checkpoint_manager.save_checkpoint(
            tmp_path, step, {"test_weight": torch.tensor(step)}, {"step": step},
            {"model_config": asdict(small_config(tokenizer)), "dataloader": {"states": [{"next": step}]}},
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


def test_v1_remains_readable_but_is_marked_without_content_hash(tmp_path):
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
    _, optimizer, loaded_metadata = checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    assert optimizer == {"test": 1}
    assert loaded_metadata["checkpoint_file_integrity"] == "no_file_content_hash"
    assert checkpoint_manager.find_last_step(tmp_path) == 1


def test_v2_manifest_failure_cannot_be_downgraded_to_v1(tmp_path):
    save(tmp_path, 1, make_tokenizer())
    meta_path = tmp_path / "meta_000001.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["checkpoint_format_version"] = 1
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(checkpoint_manager.CheckpointError, match="v1 checkpoint cannot contain a v2 manifest"):
        checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu")


def test_automatic_model_load_records_fallback_source(tmp_path):
    tokenizer = make_tokenizer()
    checkpoint_dir = tmp_path / "d1"
    weights = GPT(small_config(tokenizer)).state_dict()
    save(checkpoint_dir, 1, tokenizer, weights=weights)
    save(checkpoint_dir, 2, tokenizer, weights=weights)
    (checkpoint_dir / "model_000002.pt").write_bytes(b"broken")

    _, _, metadata = checkpoint_manager.load_model_from_dir(
        tmp_path, torch.device("cpu"), "eval", model_tag="d1",
    )
    selection = metadata["checkpoint_selection"]
    assert metadata["step"] == selection["selected_step"] == 1
    assert [entry["step"] for entry in selection["rejected_newer_steps"]] == [2]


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
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match="model config SHA-256 mismatch"):
        checkpoint_manager.load_model_from_dir(tmp_path, torch.device("cpu"), "eval", model_tag="d1")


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
    run_root = tmp_path / "run"
    directory = run_root / "base_checkpoints" / "small"
    tokenizer = make_tokenizer()
    for step in (1, 2, 3, 4):
        checkpoint_manager.save_checkpoint(
            directory, step, {"weight": torch.tensor(step)}, {"step": step},
            {"model_config": asdict(small_config(tokenizer)),
             "dataloader": {"states": [{"config": {"rank": 0, "world_size": 1}}]}},
            tokenizer=tokenizer,
        )
    metric = {"name": "val_bpb", "value": 1.0, "direction": "min",
              "protocol": {"split": "dev", "version": 1}}
    checkpoint_manager.publish_checkpoint_labels(directory, 1, best_metric=metric)
    checkpoint_manager.publish_checkpoint_labels(directory, 4, final=True)
    first = json.loads((directory / "meta_000002.json").read_text(encoding="utf-8"))
    downstream = run_root / "chatsft_checkpoints" / "small"
    downstream.mkdir(parents=True)
    (downstream / "meta_000001.json").write_text(
        json.dumps({"source_checkpoint_id": first["checkpoint_id"]}), encoding="utf-8",
    )
    before = sorted(path.relative_to(run_root) for path in run_root.rglob("*"))
    plan = checkpoint_manager.plan_checkpoint_retention(
        directory, run_root=run_root, keep_recent=1, future_versions=2,
    )
    after = sorted(path.relative_to(run_root) for path in run_root.rglob("*"))
    assert before == after and plan["dry_run"] is True
    assert {row["step"] for row in plan["entries"] if row["eligible_for_manual_cleanup"]} == {3}
    assert plan["future_bytes"] == 2 * plan["estimated_version_bytes"]
    assert plan["eligible_bytes"] == plan["entries"][2]["bytes"]


def test_misassigned_rank_data_state_is_not_selected_for_resume(tmp_path):
    tokenizer = make_tokenizer()
    for step in (1, 2):
        checkpoint_manager.save_checkpoint(
            tmp_path, step, {"weight": torch.tensor(step)}, {"step": step},
            {"model_config": asdict(small_config(tokenizer)),
             "dataloader": {"states": [{"config": {"rank": 0, "world_size": 1}}]}},
            tokenizer=tokenizer,
        )
    meta_path = tmp_path / "meta_000002.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["dataloader"]["states"][0]["config"]["rank"] = 1
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    with pytest.raises(checkpoint_manager.CheckpointError, match="data state does not match optimizer rank set"):
        checkpoint_manager.load_optimizer_checkpoint(tmp_path, 2, "cpu")
