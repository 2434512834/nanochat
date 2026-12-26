"""Static checkpoint inventory checks and live single-rank DCP publication regressions."""

import hashlib
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist

from nanochat.base_rng import capture_base_rng
from nanochat.distributed.planning import build_plan
from nanochat.distributed.recovery import WINDOW, inspect_resume, windows
from scripts.distributed_plan import main

CONFIG = Path(__file__).resolve().parents[1] / "configs/distributed/dp.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_meta(path, meta):
    raw = json.dumps(meta).encode()
    path.write_bytes(raw)
    return digest(raw)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux atomic archive publication")
def test_archive_refuses_a_destination_created_after_staging(tmp_path, monkeypatch):
    from nanochat.distributed import archive

    stage = tmp_path / "staged"
    stage.mkdir()
    payload = stage / "inventory.json"
    payload.write_bytes(b"staged archive")
    destination = tmp_path / "committed"
    original_sync = archive._sync_directory

    def create_destination(path):
        original_sync(path)
        if path == stage:
            destination.mkdir()

    monkeypatch.setattr(archive, "_sync_directory", create_destination)
    with pytest.raises(FileExistsError):
        archive._publish(stage, destination)

    assert destination.is_dir() and not list(destination.iterdir())
    assert payload.read_bytes() == b"staged archive"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux atomic archive publication")
def test_dcp_interrupted_before_commit_can_retry_same_destination(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.distributed import archive
    from test_checkpoint_manager import base_resume_metadata, make_tokenizer, optimizer_fixture, small_config

    source = tmp_path / "native"
    packed = tmp_path / "archive"
    restored = tmp_path / "restored"
    tokenizer = make_tokenizer()
    metadata = {**base_resume_metadata(), "model_config": asdict(small_config(tokenizer)),
                "training_policy": {"target_weighting": "global_valid_token"}}
    save_checkpoint(source, 1, {"weight": torch.ones(1)}, optimizer_fixture(), metadata, tokenizer=tokenizer)
    port = (tmp_path / "gloo-store").as_uri()
    dist.init_process_group("gloo", init_method=port, rank=0, world_size=1, timeout=timedelta(seconds=30))
    try:
        def aborted_publish(stage, destination):
            assert stage.joinpath("inventory.json").is_file() and destination == packed
            raise OSError("simulated interruption before archive commit")

        with monkeypatch.context() as aborted:
            aborted.setattr(archive, "_publish", aborted_publish)
            with pytest.raises(RuntimeError, match="simulated interruption before archive commit"):
                archive.transfer(source, packed, step=1)

        orphan, = tmp_path.glob(".archive-partial-*")
        assert not packed.exists() and orphan.joinpath("inventory.json").is_file()
        receipt = archive.transfer(source, packed, step=1)
        archive.transfer(packed, restored, inventory_sha256=receipt["inventory_sha256"])
    finally:
        dist.destroy_process_group()

    expected = {p.relative_to(source): p.read_bytes() for p in source.rglob("*")
                if p.is_file() and p.suffix in {".pt", ".json"}}
    actual = {p.relative_to(restored): p.read_bytes() for p in restored.rglob("*") if p.is_file()}
    assert actual == expected


@pytest.fixture
def boundary(tmp_path):
    plan = build_plan(json.loads(CONFIG.read_text()))
    ranks = plan["checkpoint"]["optimizer_ranks"]
    files = []
    for name in ["model_000003.pt", *(f"optim_000003_rank{r}.pt" for r in ranks)]:
        # Deliberately not serialized tensors. Only the inventory may pass.
        raw = name.encode()
        (tmp_path / name).write_bytes(raw)
        files.append({"path": name, "size": len(raw), "sha256": digest(raw)})
    tokenizer = b'{"fixture":1}'
    (tmp_path / "tokenizers").mkdir()
    (tmp_path / "tokenizers" / (digest(tokenizer) + ".json")).write_bytes(tokenizer)
    states = [
        {
            "version": 2,
            "config": {
                "rank": rank,
                "world_size": 4,
                "split": "train",
                "batch_size": 2,
                "sequence_length": 2048,
                "dataset_signature": "e" * 64,
                "shuffle_seed": 7,
            },
            "cursor": {"group_pos": rank, "row_pos": 0, "epoch": 1},
            "buffer": [],
            "buffer_offsets": [],
        }
        for rank in ranks
    ]
    meta = {
        **plan["model"],
        "checkpoint_format_version": 2,
        "step": 3,
        "checkpoint_id": "a" * 32,
        "parallel": plan["checkpoint"]["parallel"],
        "optimizer_ranks": ranks,
        "device_batch_size": 2,
        "user_config": {"matrix_optimizer": "muon"},
        "training_schedule": {
            "matrix_optimizer": "muon",
            "total_batch_size": 65536,
            "num_iterations": 8,
            "grad_accum_steps": 4,
            "lr_update_endpoint": True,
            "data_shuffle_seed": 7,
        },
        "training_policy": {"target_weighting": "global_valid_token"},
        "precision_policy": {"compute_dtype": "bfloat16", "device": "cpu"},
        "loop_state": {"rng_version": 2, "torch_rng_states": [capture_base_rng("cpu", rank) for rank in ranks]},
        "dataloader": {"states": states},
        "tokenizer": {"sha256": digest(tokenizer)},
        "checkpoint_manifest": {"version": 2, "files": files},
    }
    # Keep persisted input independent from the in-memory expected contract.
    return plan, tmp_path / "meta_000003.json", json.loads(json.dumps(meta))


def test_resume_cli_and_integrity(boundary):
    plan, path, meta = boundary
    sha = write_meta(path, meta)
    out = path.parent / "checked"
    main(
        ["--config", str(CONFIG), "--dry-run", "--out", str(out), "--resume-meta", str(path), "--resume-sha256", sha]
    )
    result = json.loads((out / "plan.json").read_bytes())["resume"]
    assert not result["exact_replay_verified"] and not result["tensor_state_verified"]
    assert result["dcp_windows"] == 7
    assert result["inventory"]["training_world"] == 4
    with pytest.raises(ValueError, match="metadata SHA"):
        inspect_resume(plan, path, "0" * 64)
    shard = path.parent / "optim_000003_rank3.pt"
    shard.write_bytes(b"x" * shard.stat().st_size)
    with pytest.raises(ValueError, match="SHA"):
        inspect_resume(plan, path, sha)
    shard.unlink()
    with pytest.raises(FileNotFoundError):
        inspect_resume(plan, path, sha)
    shard.symlink_to(path)
    with pytest.raises(OSError):
        inspect_resume(plan, path, sha)


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m.update(step=4),
        lambda m: m.update(checkpoint_kind="diagnostic"),
        lambda m: m.update(checkpoint_id="changed"),
        lambda m: m.update(model_config_sha256="f" * 64),
        lambda m: m["model_config"].update(n_layer=10),
        lambda m: m["parallel"].update(data_parallel=8),
        lambda m: m["parallel"].update(fsdp=0),
        lambda m: m["optimizer_ranks"].pop(),
        lambda m: m["checkpoint_manifest"]["files"].pop(),
        lambda m: m["checkpoint_manifest"]["files"][1].update(path="../other"),
        lambda m: m["checkpoint_manifest"]["files"][1].update(path="model_000003.pt"),
        lambda m: m["checkpoint_manifest"]["files"][1].update(size=True),
        lambda m: m["loop_state"]["torch_rng_states"].pop(),
        lambda m: m["loop_state"]["torch_rng_states"][2].update(rank=1),
        lambda m: m["loop_state"]["torch_rng_states"][2].update(cpu=[]),
        lambda m: m["dataloader"]["states"][1]["config"].update(dataset_signature="d" * 64),
        lambda m: m["dataloader"]["states"][1]["cursor"].update(group_pos=2),
        lambda m: m["dataloader"]["states"][1].update(buffer=[3]),
        lambda m: m["training_schedule"].update(grad_accum_steps=2),
        lambda m: m["training_schedule"].update(matrix_optimizer="adamw"),
        lambda m: m.update(amp_scaler={"scale": 1}),
        lambda m: m["training_policy"].update(target_weighting="rank"),
        lambda m: m["tokenizer"].update(sha256="../"),
    ],
)
def test_reject_resume_drift(boundary, damage):
    plan, path, meta = boundary
    damage(meta)
    with pytest.raises(ValueError):
        inspect_resume(plan, path, write_meta(path, meta))


def test_fp16_budget_and_mixed_topology(boundary):
    _, path, meta = boundary
    config = json.loads(CONFIG.read_bytes())
    config["model"]["compute_dtype"] = "float16"
    plan = build_plan(config)
    meta.update(plan["model"])
    meta["precision_policy"]["compute_dtype"] = "float16"
    with pytest.raises(ValueError, match="GradScaler"):
        inspect_resume(plan, path, write_meta(path, meta))
    meta["amp_scaler"] = {
        "scale": 128.0,
        "growth_interval": 20,
        "_growth_tracker": 2,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
    }
    meta["optimization_run"] = {"budget": {"total_gpu_seconds": 100, "used_gpu_seconds": 42}}
    ledger = path.parent / "budget_ledger.json"
    sha = write_meta(path, meta)
    with pytest.raises(ValueError, match="ledger"):
        inspect_resume(plan, path, sha)
    ledger.write_text('{"total_gpu_seconds":100,"used_gpu_seconds":41}')
    with pytest.raises(ValueError, match="ledger"):
        inspect_resume(plan, path, sha)
    ledger.write_text('{"total_gpu_seconds":100,"used_gpu_seconds":42}')
    assert inspect_resume(plan, path, sha)["dcp_windows"] == 8
    mixed = build_plan(json.loads((CONFIG.parent / "example.json").read_bytes()))
    with pytest.raises(ValueError, match="native distributed"):
        inspect_resume(mixed, path, sha)


def test_partition_windows_cover_each_byte():
    files = {"model_000003.pt": {"size": WINDOW + 1}, "meta_000003.json": {"size": WINDOW}}
    assert list(windows(files)) == [
        ("part-00000000", "meta_000003.json", 0, WINDOW),
        ("part-00000001", "model_000003.pt", 0, WINDOW),
        ("part-00000002", "model_000003.pt", WINDOW, 1),
    ]
    with pytest.raises(ValueError):
        list(windows({"../escape": {"size": 1}}))


def test_archive_bytes_checked_before_any_loader(boundary):
    import torch

    from nanochat.distributed.archive import FORMAT, _read_archive, _try_io

    plan, path, meta = boundary
    native = inspect_resume(plan, path, write_meta(path, meta))["inventory"]
    root = path.parent / "archive"
    root.mkdir()
    parts = {}
    for name, *_ in windows(native["files"]):
        part = root / name
        part.mkdir()
        parts[name] = {}
        for item in (".metadata", "__0_0.distcp"):
            raw = (name + item).encode()
            (part / item).write_bytes(raw)
            parts[name][item] = {"size": len(raw), "sha256": digest(raw)}
    document = {"format": FORMAT, "torch": str(torch.__version__), "native": native, "parts": parts}
    inventory = root / "inventory.json"
    sha = write_meta(inventory, document)
    assert _read_archive(root, sha) == native
    assert _try_io(lambda: _read_archive(root, sha)) == [native, None]
    with pytest.raises(ValueError, match="SHA-256"):
        _read_archive(root, "0" * 64)
    (part / ".metadata").write_bytes(b"other")
    result, error = _try_io(lambda: _read_archive(root, sha))
    assert result is None and "partition SHA-256 mismatch" in error
    (root / "extra").mkdir()
    with pytest.raises(ValueError, match="partition index"):
        _read_archive(root, sha)
    assert not torch.distributed.is_initialized()
