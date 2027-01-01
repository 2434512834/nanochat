"""Resource and checkpoint regression cases. These use only temporary local state."""

from dataclasses import asdict
from datetime import timedelta
import errno
import json
from pathlib import Path

from filelock import Timeout
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.checkpoint_manager import CheckpointError, find_last_step, save_checkpoint
from nanochat.checkpoint_retention import plan_checkpoint_retention
from nanochat.disk_preflight import checkpoint_policy, require_persistent_storage
from nanochat.training_ops import resource_budget, resources
from nanochat.training_ops.resources import TrainingBudget, read_budget, resource_preflight
from scripts.training_resources import main
from test_checkpoint_manager import base_resume_metadata, checkpoint_weights_fixture, make_tokenizer, optimizer_fixture, small_config


def test_reservation_is_not_an_update_and_retries_consume_work(tmp_path):
    path = tmp_path / "campaign.json"
    config = dict(max_steps=2, max_input_tokens=32, max_supervised_tokens=15,
                  max_samples=8, max_flops=100, warmup_steps=0)
    bounds = dict(input_tokens=8, supervised_tokens=5, samples=2, flops=20)
    with TrainingBudget(config, path, gpu_count=0, stage="sft") as guard:
        assert guard.reserve(**bounds)
        with pytest.raises(RuntimeError, match="pending"):
            guard.snapshot()
        with pytest.raises(RuntimeError, match="settled"):
            guard.reserve(**bounds)
        guard.complete(updated=False, seconds=1, supervised_tokens=0)
        assert guard.reserve(**bounds)
        guard.complete(seconds=2, supervised_tokens=3)
        saved = guard.snapshot()
        assert saved["state"]["used"] == dict(steps=1, input_tokens=16, supervised_tokens=3,
                                               samples=4, flops=40)
        assert saved["state"]["gpu_seconds"] == 0
        assert saved["forecast"]["observed_step_seconds"]["p95"] == 2
    with TrainingBudget(config, path, gpu_count=1, stage="cpt", saved=saved) as resumed:
        assert resumed.reserve(**bounds)
        resumed.complete(seconds=1)
        assert not resumed.reserve(**bounds)
        assert resumed.reason == "max_steps"
    assert read_budget(path)["state"]["used"]["steps"] == 2


def test_interrupted_reservation_cannot_be_charged_twice_or_refunded(tmp_path):
    path = tmp_path / "run.json"
    config = dict(max_input_tokens=16)
    with TrainingBudget(config, path, gpu_count=2, stage="base") as first:
        assert first.reserve(input_tokens=16)
        with pytest.raises(Timeout):
            TrainingBudget(config, path, gpu_count=2, stage="base")
        # Simulate losing the worker before completion. Keep the on-disk active flag.
        first.lock.release()
    with TrainingBudget(config, path, gpu_count=2, stage="base") as second:
        assert not second.reserve(input_tokens=1)
        assert second.reason == "max_input_tokens"
        state = second.snapshot()["state"]
        assert state["interrupted_reservations"] == 1
        assert state["used"]["input_tokens"] == 16
    with pytest.raises(ValueError, match="policy"):
        TrainingBudget({"max_input_tokens": 17}, path, gpu_count=2, stage="base")


def test_corrupt_or_rolled_back_budget_is_rejected(tmp_path):
    path = tmp_path / "run.json"
    with TrainingBudget({}, path, gpu_count=0, stage="base") as guard:
        initial = path.read_bytes()
        assert guard.reserve(input_tokens=1)
        guard.complete(seconds=1)
        saved = guard.snapshot()
    path.write_bytes(initial)
    with pytest.raises(ValueError, match="predates"):
        TrainingBudget({}, path, gpu_count=0, stage="base", saved=saved)
    damaged = json.loads(initial)
    damaged["state"]["seconds"] = 100.0
    path.write_text(json.dumps(damaged), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        read_budget(path)
    with pytest.raises(ValueError, match="original"):
        TrainingBudget({}, tmp_path / "other", gpu_count=0, stage="base", saved=saved)


@pytest.mark.parametrize("config", [
    dict(max_hours=float("inf")), dict(max_steps=True), dict(max_epoch=-1),
    dict(deadline_utc="2025-01-01"), dict(max_step=1), dict(window_size=0),
])
def test_invalid_budget_inputs_are_rejected(tmp_path, config):
    with pytest.raises(ValueError):
        TrainingBudget(config, tmp_path / "invalid", gpu_count=1, stage="base")


def test_deadline_and_gpu_reserve_protect_last_save(tmp_path):
    config = dict(max_hours=2, max_gpu_hours=1, save_reserve_seconds=5,
                  validation_reserve_seconds=3, expected_step_seconds=2)
    with TrainingBudget(config, tmp_path / "budget", gpu_count=2, stage="sft",
                        initial_seconds=1790) as guard:
        assert not guard.reserve()
        assert guard.reason == "max_gpu_hours"
    with TrainingBudget(dict(deadline_utc="2000-01-01T00:00:00Z"), tmp_path / "past",
                        gpu_count=0, stage="sft") as guard:
        assert not guard.reserve()
        assert guard.reason == "deadline_utc"


def test_mandatory_counters_and_timing_window(tmp_path):
    config = dict(max_epoch=2, max_samples=20, warmup_steps=1, window_size=3, planned_steps=6)
    with TrainingBudget(config, tmp_path / "budget", gpu_count=0, stage="base") as guard:
        assert not guard.reserve(samples=1)
        assert not guard.reserve(epoch=1)
        for value in [1000, 200, 1, 2, 7]:
            assert guard.reserve(epoch=1, samples=3)
            guard.complete(seconds=value, samples=2)
        projection = guard.snapshot()["forecast"]
        assert projection["observed_step_seconds"] == {"p50": 2, "p90": 7, "p95": 7}
        assert projection["remaining_steps"] == 1
        assert not guard.reserve(epoch=3, samples=1)
        assert guard.reason == "max_epoch"


def test_dynamic_disk_stop_before_next_attempt(tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        raise OSError(errno.ENOSPC, "cannot fit a new version")

    monkeypatch.setattr(resource_budget, "check_free_space", reject)
    with TrainingBudget({}, tmp_path / "ledger", gpu_count=0, stage="base",
                        checkpoint_dir=tmp_path, checkpoint=dict(persistent=False)) as guard:
        assert not guard.reserve()
        assert "cannot fit" in guard.reason
        assert guard.snapshot()["state"]["used"]["steps"] == 0


def test_shared_mount_reservations_do_not_pool_space(monkeypatch):
    def report(path):
        dev = 2 if str(path) == "/checkpoints" else 1
        return dict(path=str(path), device=dev, writable=True, type="ext4", volatile=False,
                    free_bytes=100 * 1024 ** 2 if dev == 2 else 1024 ** 3)

    monkeypatch.setattr(resources, "filesystem_report", report)
    issues = []
    result = resources._storage("/checkpoints", {"weights": 55 * 1024 ** 2, "optimizer_state": 0},
                                1, checkpoint_policy({"future_versions": 2, "reserve_bytes": 0}),
                                dict(min_temp_bytes=123, min_shared_memory_bytes=0), issues)
    assert result["by_device"]["1"]["required_bytes"] == 123
    assert result["by_device"]["2"]["required_bytes"] == result["required_free_bytes"]
    assert any("insufficient disk" in issue for issue in issues)


def test_cpu_resource_projection_matches_real_tensor_layout(tmp_path):
    tok = make_tokenizer()
    config = small_config(tok)
    # A CUDA-visible host may otherwise initialize the CPU model with BF16 embeddings.
    config.compute_dtype = "float32"
    report = resource_preflight(config, tmp_path, device="cpu", dtype="float32", micro_batch=2,
                                global_batch_tokens=48, sequence_len=8,
                                checkpoint=dict(persistent=False, reserve_bytes=0))
    assert report["status"] == "READY_WITH_WARNINGS", report
    model = resources.GPT(config)
    model.init_weights()
    assert model.compute_dtype == torch.float32
    optimizer = model.setup_optimizer()
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    optimizer.step()
    live = resources.live_resources(model, optimizer, "cpu", tmp_path)
    estimates = report["memory"]["components_bytes"]
    assert estimates["weights"] == live["parameter_bytes"]
    assert estimates["gradients"] == live["gradient_bytes"]
    assert estimates["optimizer_state"] == live["optimizer_state_bytes"]
    assert report["budget"]["accumulation_steps"] == 3
    assert report["memory"]["measured_peak_bytes"] is None
    assert all(row["micro_batch"] * row["accumulation_steps"] * 8 == 48
               for row in report["memory"]["micro_batch_candidates"])


def test_microbatch_incompatibility_keeps_existing_batch_target(tmp_path):
    report = resource_preflight(small_config(make_tokenizer()), tmp_path, device="cpu",
                                dtype="float32", micro_batch=4, global_batch_tokens=48,
                                sequence_len=8, checkpoint=dict(persistent=False))
    assert report["status"] == "BLOCKED"
    assert report["budget"]["accumulation_steps"] is None
    assert report["budget"]["global_batch_tokens"] == 48
    assert any(not row["preserves_global_batch"] for row in report["memory"]["micro_batch_candidates"])


def _save(path, step, *, kind="latest", bad=None):
    tok = make_tokenizer()
    metadata = {"checkpoint_policy": {"kind": kind, "persistent": False},
                **base_resume_metadata(), "model_config": asdict(small_config(tok))}
    weights = checkpoint_weights_fixture(tok, float("nan") if bad == "model" else 1.)
    state = optimizer_fixture()
    parameter = weights["smear_lambda"]
    state["state"][0]["exp_avg"] = torch.full_like(parameter, float("inf") if bad == "optimizer" else 1.)
    state["state"][0]["exp_avg_sq"] = torch.ones_like(parameter)
    save_checkpoint(path, step, weights, state, metadata, tokenizer=tok)


@pytest.mark.parametrize("bad", ["model", "optimizer"])
def test_nonfinite_publication_preserves_last_healthy_version(tmp_path, bad):
    _save(tmp_path, 1)
    with pytest.raises(CheckpointError):
        _save(tmp_path, 2, bad=bad)
    assert not (tmp_path / "meta_000002.json").exists()
    assert find_last_step(tmp_path, purpose="resume") == 1


def _bad_shard_worker(rank, path, uri):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        tok = make_tokenizer()
        meta = dict(model_config=asdict(small_config(tok)), checkpoint_policy=dict(persistent=False),
                    dataloader={"states": [{"rank": 0}, {"rank": 1}]})
        shard = {"exp_avg": torch.tensor(float("inf") if rank else 1.)}
        with pytest.raises(CheckpointError, match="rank 1.*Nonfinite"):
            save_checkpoint(path, 2, checkpoint_weights_fixture(tok), shard, meta, rank=rank, tokenizer=tok)
    finally:
        dist.destroy_process_group()


def test_one_nonfinite_shard_stops_every_rank_before_publication(tmp_path):
    _save(tmp_path, 1)
    mp.spawn(_bad_shard_worker, args=(tmp_path, (tmp_path / "store").as_uri()), nprocs=2, join=True)
    assert not (tmp_path / "meta_000002.json").exists()
    assert not list(tmp_path.glob("*_000002*.pt"))
    assert find_last_step(tmp_path, purpose="resume") == 1


def test_incomplete_version_blocks_cleanup_and_diagnostics_do_not_promote(tmp_path):
    for step in range(1, 4):
        _save(tmp_path, step)
    _save(tmp_path, 4, kind="diagnostic")
    (tmp_path / "model_000005.pt").write_bytes(b"partial")
    report = plan_checkpoint_retention(tmp_path, run_root=tmp_path, keep_recent=1)
    assert report["dry_run"] and report["eligible_bytes"] == 0
    assert report["last_healthy_step"] == 3
    assert report["incomplete_or_in_progress"] == ["model_000005.pt"]
    assert find_last_step(tmp_path, purpose="resume") == 3
    assert find_last_step(tmp_path, purpose="model") == 3


def test_explicit_persistent_policy_rejects_volatile_mount():
    with pytest.raises(ValueError, match="volatile"):
        require_persistent_storage(dict(path="/dev/shm/exp", volatile=True, type="tmpfs", writable=True))
    with pytest.raises(ValueError, match="diagnostic"):
        checkpoint_policy(dict(check_finite=False))


def test_resource_cli_fails_closed_on_duplicate_fields(tmp_path):
    source = tmp_path / "invalid.json"
    source.write_bytes(b'{"device":"cpu","device":"cuda"}')
    assert main(["preflight", "--config", str(source), "--checkpoint-dir", str(tmp_path)]) == 2


def test_sm80_resource_recipes_share_architecture_but_keep_device_budgets():
    from scripts.training_resources import _read_profile

    directory = Path(__file__).resolve().parents[1] / "configs/training/resources"
    a100, a800 = (_read_profile(directory / f"{name}.json") for name in ("a100", "a800"))
    assert a100["model_config"] == a800["model_config"]
    assert a100["schedule"] == a800["schedule"]
    assert (a100["gpu_profile"], a800["gpu_profile"]) == ("a100", "a800")
    assert (a100["training_budget"]["max_gpu_hours"], a800["training_budget"]["max_gpu_hours"]) == (12, 7)


def test_oom_is_a_terminal_diagnosis_with_exact_batch_candidates():
    result = resources.oom_advice(6, 128, 1536, 2)
    assert not result["retry_current_step"] and not result["publish_partial_state"]
    assert [row["micro_batch"] for row in result["candidates"]] == [3, 2, 1]
    assert resources.oom_advice(1, 128, 1536, 2)["candidates"] == []
