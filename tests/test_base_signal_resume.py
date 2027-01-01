"""Run the real Base entry point against isolated data and checkpoint paths."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from tokenizer_test_helpers import make_tokenizer


_RUN_BASE = """
import os
import runpy
import signal
import sys
import torch

# Keep this integration test focused on signal/save/resume instead of Dynamo's
# compilation cache and startup cost. Model, optimizer, loader, and checkpoint
# code still run through their real training entry points.
def no_compile(model=None, **kwargs):
    return (lambda function: function) if model is None else model
torch.compile = no_compile
if os.getenv("NANOCHAT_TEST_NO_TRAIN_READ") == "1":
    from nanochat import dataloader
    original_loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    def reject_train_read(*args, **kwargs):
        if kwargs.get("split") == "train":
            raise AssertionError("Evaluation-only restart tried to read Train data")
        return original_loader(*args, **kwargs)
    dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = reject_train_read
failure = os.getenv("NANOCHAT_TEST_FINAL_FAILURE")
if failure in ("validation", "exit"):
    import eval.loss_eval as loss_eval
    def fail_validation(*args, **kwargs):
        if failure == "exit":
            os._exit(75)
        raise RuntimeError("injected validation failure")
    loss_eval.evaluate_bpb = fail_validation
if failure in ("core", "missing", "core-recovered"):
    import eval.base_eval as base_eval
    def fail_core(*args, **kwargs):
        if failure == "core-recovered":
            return {"core_metric": 0.0, "centered_results": {}}
        if failure == "missing":
            raise FileNotFoundError("injected missing CORE resources")
        raise RuntimeError("injected CORE failure")
    base_eval.evaluate_core = fail_core
if failure == "preview":
    from nanochat.engine import Engine
    def fail_preview(*args, **kwargs):
        raise RuntimeError("injected preview failure")
    Engine.generate_batch = fail_preview
if failure in ("checkpoint", "finalize", "labels"):
    import nanochat.checkpoint_manager as manager
    import json
    save_bytes = manager._save_bytes
    def fail_save(path, payload, *args, **kwargs):
        if (failure == "checkpoint" and path.name == "meta_000002.json"
                or failure == "finalize" and path.name.startswith(".meta-finalize-")
                or failure == "labels" and path.name.startswith(".labels-") and "final" in json.loads(payload)):
            raise OSError("injected metadata write failure")
        return save_bytes(path, payload, *args, **kwargs)
    manager._save_bytes = fail_save
if os.getenv("NANOCHAT_TEST_BPB"):
    import eval.loss_eval as loss_eval
    original_eval = loss_eval.evaluate_bpb
    scores = iter(map(float, os.environ["NANOCHAT_TEST_BPB"].split(",")))
    def scored_eval(*args, **kwargs):
        return {**original_eval(*args, **kwargs), "bpb": next(scores)}
    loss_eval.evaluate_bpb = scored_eval
if os.environ.get('NANOCHAT_TEST_SIGNAL_AFTER_UPDATE') == '1':
    from nanochat.run_identity import RunRecorder
    original_log = RunRecorder.log
    sent = False
    def log_then_signal(self, event, *, step=None, **fields):
        global sent
        original_log(self, event, step=step, **fields)
        if not sent and event == 'update' and step == 1:
            sent = True
            os.kill(os.getpid(), signal.SIGTERM)
    RunRecorder.log = log_then_signal
if os.environ.get("NANOCHAT_TEST_EXIT_AFTER_FINALIZE") == "1":
    import nanochat.checkpoint_manager as manager
    finalize = manager.finalize_base_checkpoint
    def exit_after_finalize(*args, **kwargs):
        finalize(*args, **kwargs)
        os._exit(75)
    manager.finalize_base_checkpoint = exit_after_finalize
sys.argv = ['scripts.base_train', *sys.argv[1:]]
runpy.run_module('scripts.base_train', run_name='__main__')
"""


def _make_tokenizer(directory):
    make_tokenizer(merges=False).save(directory)


def _write_shard(path, *, offset):
    path.parent.mkdir(parents=True)
    # Several short documents fit in one sequence, exercising target masks.
    texts = [f"e{offset + index}" for index in range(16)]
    pq.write_table(pa.table({"text": texts}), path, row_group_size=4)


def _run_training(args, *, base_dir, send_signal, offline=False, profile=True):
    env = os.environ.copy()
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(name, None)
    env.pop("NANOCHAT_DATASET_DIR", None)
    env.update(
        NANOCHAT_BASE_DIR=str(base_dir), NANOCHAT_DTYPE="float32",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_MODE="disabled",
        NANOCHAT_TEST_SIGNAL_AFTER_UPDATE="1" if send_signal else "0",
        NANOCHAT_OFFLINE="1" if offline else "0",
    )
    profile_args = [f"--train-profile-dir={base_dir / 'profile'}"] if profile else []
    return subprocess.run(
        [sys.executable, "-c", _RUN_BASE, *args, *profile_args],
        cwd=Path(__file__).resolve().parents[1],
        env=env, capture_output=True, text=True, timeout=180,
    )


def _events(directory):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text(
        encoding="utf-8",
    ).splitlines()]


def _assert_same_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_same_state(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected))
        assert len(actual) == len(expected)
        for current, reference in zip(actual, expected):
            _assert_same_state(current, reference)
    else:
        assert actual == expected


def _replay_prefetched_batch(meta, tokenizer, dataset_dir):
    """Read the checkpoint's first unconsumed batch through the real loader."""
    saved = meta["dataloader"]["states"][0]
    config = saved["config"]
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, config["batch_size"], config["sequence_length"],
        split="train", device=torch.device("cpu"), resume_state_dict=saved,
        data_dir=dataset_dir, shuffle_seed=config["shuffle_seed"],
        shuffle_buffer_size=config.get("shuffle_buffer_size", 0),
        shuffle_active_groups=config.get("shuffle_active_groups", 4),
        shuffle_buffer_bytes=config.get("shuffle_buffer_bytes", 256 * 1024**2),
        buffer_size=config["buffer_size"],
        row_group_cache_bytes=config.get("row_group_cache_bytes", 0),
        tokenizer_batch_size=config["tokenizer_batch_size"],
        packing_policy="obfd" if config["packing_algorithm"] == "obfd_window_v1" else "fifo_bestfit",
        independent_documents=config["independent_documents"],
        bad_sample_policy=config["bad_sample_policy"],
        max_document_chars=config["max_document_chars"],
        max_document_tokens=config["max_document_tokens"],
        track_packed_refs=config["track_packed_refs"],
        reject_cross_split_duplicates=config["reject_cross_split_duplicates"],
    )
    try:
        batch = next(loader)
        assert len(batch) == 4
        return batch[0].clone(), batch[1].clone(), batch[3].clone()
    finally:
        loader.close()


def _assert_trajectory_state(actual, expected):
    _assert_same_state(actual["dataloader"]["states"], expected["dataloader"]["states"])
    for key in ("min_val_bpb", "smooth_train_loss",
                "cumulative_data_metrics", "source_supervised_tokens",
                "domain_supervised_tokens", "torch_rng_states"):
        _assert_same_state(actual["loop_state"][key], expected["loop_state"][key])


def test_base_overlap_training(tmp_path):
    base = tmp_path / "base"
    _make_tokenizer(base / "tokenizer")
    for split in ("train", "val"):
        folder = tmp_path / "dataset" / split
        folder.mkdir(parents=True)
        pq.write_table(pa.table({"text": [split + str(i) * 40 for i in range(8)]}),
                       folder / "tiny.parquet", row_group_size=4)
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=8", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1",
        "--total-batch-size=16", "--num-iterations=2", "--context-overlap=2",
        "--long-doc-fraction=0.6", "--track-packed-refs", "--packing-buffer-size=4",
        "--packing-policy=fifo_bestfit",
        "--eval-every=1", "--eval-tokens=16", "--core-metric-every=-1",
        "--sample-every=-1", "--save-every=1", "--model-tag=overlap",
        f"--dataset-path={tmp_path / 'dataset'}",
    ]
    result = _run_training(args, base_dir=base, send_signal=False)
    assert result.returncode == 0, result.stdout + result.stderr
    directory = base / "base_checkpoints" / "overlap"
    meta = json.loads((directory / "meta_000002.json").read_text())
    counters = meta["loop_state"]["cumulative_data_metrics"]
    assert counters["overlap_tokens"] == 6
    assert counters["supervised_tokens"] == 26
    assert counters["pending_tail_tokens"] == 19
    assert counters["omitted_history_tokens"] == 36
    assert counters["targets_with_omitted_history"] == 18
    assert counters["omitted_history_token_target_pairs"] == 216
    assert counters["body_input_tokens"] == 28
    assert counters["packed_segment_bos_tokens"] == 4
    assert "fetch_ns" not in counters
    identity = meta["run_identity"]
    events = _events(directory / "run_records" / identity["run_id"] / identity["attempt_id"])
    assert any(e["event"] == "context_validation" and e["prefix_loss"]["0"]["targets"] for e in events)
    stats = [e["packing_stats"] for e in events if e["event"] == "update"][-1]
    assert stats["data/segment_p90_upper"] == 8
    assert stats["data/overlap_slot_share"] == 6 / 32
    assert stats["data/omitted_history_tokens"] == counters["omitted_history_tokens"]
    assert stats["data/targets_with_omitted_history"] == counters["targets_with_omitted_history"]
    assert stats["data/omitted_history_token_target_pairs"] == 216
    assert stats["data/long_body_share"] == 1
    assert sum(stats["data/source_token_share"].values()) == 1


@pytest.mark.parametrize("cache_mib", [0, 1])
def test_base_sigterm_saves_one_boundary_then_resumes_same_two_step_plan(tmp_path, cache_mib):
    base_dir = tmp_path / "base"
    dataset_dir = tmp_path / "dataset"
    _make_tokenizer(base_dir / "tokenizer")
    _write_shard(dataset_dir / "train" / "tiny.parquet", offset=0)
    _write_shard(dataset_dir / "val" / "tiny.parquet", offset=100)
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=8", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1",
        "--max-grad-norm=0.1",
        "--total-batch-size=8", "--num-iterations=2",
        "--packing-buffer-size=4", "--eval-every=-1", "--eval-tokens=0",
        "--core-metric-every=-1", "--sample-every=-1", "--save-every=1",
        "--model-tag=signal-test", f"--dataset-path={dataset_dir}",
    ]

    if cache_mib:
        args.extend([f"--row-group-cache-mib={cache_mib}", "--target-param-data-ratio=-1"])
    from nanochat.prefetch import SUPPORTED
    if SUPPORTED and cache_mib:
        args.append("--prefetch")
    interrupted = _run_training(args, base_dir=base_dir, send_signal=True)
    assert interrupted.returncode == 0, interrupted.stdout + interrupted.stderr
    checkpoint_dir = base_dir / "base_checkpoints" / "signal-test"
    assert sorted(path.name for path in checkpoint_dir.glob("meta_*.json")) == ["meta_000001.json"]
    first_metadata = json.loads((checkpoint_dir / "meta_000001.json").read_text(encoding="utf-8"))
    assert first_metadata["checkpoint_saved_wall_time"] > 0
    assert first_metadata["optimization_run"]["status"] == "signal_stopped"
    assert first_metadata["training_schedule"]["num_iterations"] == 2
    assert first_metadata["training_schedule"]["lr_update_endpoint"] is True
    from scripts.model_scale import preview_model
    from scripts.training_cli import base_parser
    from nanochat.training_config import BASE_REFERENCE_BATCH_SIZE

    reference_args = base_parser().parse_args(args)
    reference_args.depth = 12
    reference_model = preview_model(reference_args, first_metadata["model_config"]["vocab_size"], "float32")
    counts = reference_model.num_scaling_params()
    reference_tokens = 12 * (counts["transformer_matrices"] + counts["lm_head"])
    expected_decay = 0.28 * (8 / BASE_REFERENCE_BATCH_SIZE) ** 0.5 * reference_tokens / 16
    assert first_metadata["training_schedule"]["weight_decay_scaled"] == pytest.approx(expected_decay)
    assert first_metadata["training_policy"]["max_grad_norm"] == 0.1
    report = first_metadata["training_policy"]["attention_preflight"]
    assert report["training_backend"] == "sdpa" and report["status"] == "not_applicable"
    assert json.loads((checkpoint_dir / "attention_preflight" / report["file"]).read_text()) == report
    assert first_metadata["checkpoint_format_version"] == 2
    first_weights, first_optimizer, restored_meta, first_tokenizer = load_checkpoint_with_tokenizer(
        checkpoint_dir, 1, torch.device("cpu"), load_optimizer=True,
    )
    assert first_optimizer is not None
    assert restored_meta["checkpoint_file_integrity"] == "sha256_model_and_optimizer"
    first_identity = first_metadata["run_identity"]
    first_attempt = checkpoint_dir / "run_records" / first_identity["run_id"] / first_identity["attempt_id"]
    assert [(event["event"], event["step"]) for event in _events(first_attempt)
            if event["event"] in {"update", "checkpoint", "finished"}] == [
                ("update", 1), ("checkpoint", 1), ("finished", 1),
            ]
    assert _events(first_attempt)[-1]["status"] == "signal_stopped"
    assert not _events(first_attempt)[-1]["final_evaluation_complete"]

    assert first_metadata["dataloader"]["states"][0]["config"].get("row_group_cache_bytes", 0) == cache_mib * 1024**2
    resume_args = [arg for arg in args if not arg.startswith("--row-group-cache-mib=")]
    recovery = ["--resume", "--run-id", first_identity["run_id"]] if cache_mib else ["--resume"]
    resumed = _run_training([*resume_args, *recovery], base_dir=base_dir, send_signal=False)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert sorted(path.name for path in checkpoint_dir.glob("meta_*.json")) == [
        "meta_000001.json", "meta_000002.json",
    ]
    final_metadata = json.loads((checkpoint_dir / "meta_000002.json").read_text(encoding="utf-8"))
    assert final_metadata["optimization_run"]["status"] == "complete"
    assert final_metadata["training_schedule"]["num_iterations"] == 2
    assert final_metadata["training_schedule"] == first_metadata["training_schedule"]
    assert final_metadata["training_policy"]["max_grad_norm"] == 0.1
    final_identity = final_metadata["run_identity"]
    assert final_identity["run_id"] == first_identity["run_id"]
    assert final_identity["attempt_id"] != first_identity["attempt_id"]
    second_attempt = checkpoint_dir / "run_records" / final_identity["run_id"] / final_identity["attempt_id"]
    second_events = _events(second_attempt)
    assert not second_events[-1]["final_evaluation_complete"], "validation is disabled for this run"
    assert [(event["event"], event["step"]) for event in second_events
            if event["event"] in {"resumed", "update", "checkpoint", "finished"}] == [
                ("resumed", 1), ("update", 2), ("checkpoint", 2), ("finished", 2),
            ]
    final_weights, final_optimizer, final_meta, final_tokenizer = load_checkpoint_with_tokenizer(
        checkpoint_dir, 2, torch.device("cpu"), load_optimizer=True,
    )
    assert final_optimizer is not None
    for group in final_optimizer["param_groups"]:
        assert group["lr"] == group["initial_lr"] * 0.05
    assert final_meta["checkpoint_file_integrity"] == "sha256_model_and_optimizer"

    # The uninterrupted reference has the same N=2 schedule, seed, data and
    # optimizer policy. Stopping after K=1 must replay that exact trajectory.
    reference_base = tmp_path / "reference"
    _make_tokenizer(reference_base / "tokenizer")
    reference = _run_training([*args, "--no-prefetch"], base_dir=reference_base, send_signal=False)
    assert reference.returncode == 0, reference.stdout + reference.stderr
    reference_dir = reference_base / "base_checkpoints" / "signal-test"
    reference_weights, reference_optimizer, reference_meta, reference_tokenizer = load_checkpoint_with_tokenizer(
        reference_dir, 2, torch.device("cpu"), load_optimizer=True,
    )
    assert reference_optimizer is not None
    assert reference_meta["training_schedule"] == final_meta["training_schedule"]
    reference_first_weights, reference_first_optimizer, reference_first_meta, _ = load_checkpoint_with_tokenizer(
        reference_dir, 1, torch.device("cpu"), load_optimizer=True,
    )
    _assert_same_state(first_weights, reference_first_weights)
    _assert_same_state(first_optimizer, reference_first_optimizer)
    _assert_trajectory_state(restored_meta, reference_first_meta)
    _assert_same_state(final_optimizer, reference_optimizer)
    _assert_trajectory_state(final_meta, reference_meta)
    # Optimizer param groups include the effective LR and Muon momentum at each update.
    for resumed_state, uninterrupted_state in ((first_optimizer, reference_first_optimizer),
                                                (final_optimizer, reference_optimizer)):
        _assert_same_state(
            [(group["lr"], group.get("momentum")) for group in resumed_state["param_groups"]],
            [(group["lr"], group.get("momentum")) for group in uninterrupted_state["param_groups"]],
        )
    for resumed_meta, resumed_tokenizer, reference_at_step, reference_tok in (
        (restored_meta, first_tokenizer, reference_first_meta, reference_tokenizer),
        (final_meta, final_tokenizer, reference_meta, reference_tokenizer),
    ):
        resumed_batch = _replay_prefetched_batch(resumed_meta, resumed_tokenizer, dataset_dir)
        reference_batch = _replay_prefetched_batch(reference_at_step, reference_tok, dataset_dir)
        _assert_same_state(resumed_batch, reference_batch)
        assert (resumed_batch[1] == -1).any()
        assert not (resumed_batch[1] == resumed_tokenizer.get_bos_token_id()).any()
        assert resumed_meta["training_policy"]["independent_documents"] is True
        assert resumed_meta["training_policy"]["reset_document_positions"] is False
    assert final_weights.keys() == reference_weights.keys()
    for name in final_weights:
        torch.testing.assert_close(final_weights[name], reference_weights[name], atol=0, rtol=0)
    reference_identity = reference_meta["run_identity"]
    reference_attempt = (reference_dir / "run_records" / reference_identity["run_id"]
                         / reference_identity["attempt_id"])
    interrupted_updates = [event for event in _events(first_attempt) + second_events
                           if event["event"] == "update"]
    reference_updates = [event for event in _events(reference_attempt) if event["event"] == "update"]
    assert [(event["step"], event["valid_targets"], event["loss_nats_sum"])
            for event in interrupted_updates] == [
                (event["step"], event["valid_targets"], event["loss_nats_sum"])
                for event in reference_updates
            ]


def test_terminal_signal_resume_finishes_evaluation_offline_without_rewriting_weights(tmp_path, monkeypatch):
    base_dir = tmp_path / "base"
    dataset_dir = tmp_path / "dataset"
    _make_tokenizer(base_dir / "tokenizer")
    _write_shard(dataset_dir / "train" / "tiny.parquet", offset=0)
    _write_shard(dataset_dir / "val" / "tiny.parquet", offset=100)
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=8", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1",
        "--total-batch-size=8", "--num-iterations=1", "--packing-buffer-size=4",
        "--eval-every=1", "--eval-final-only", "--eval-tokens=8", "--core-metric-every=-1",
        "--sample-every=-1", "--save-every=-1", "--model-tag=terminal-test",
        f"--dataset-path={dataset_dir}",
    ]
    interrupted = _run_training(args, base_dir=base_dir, send_signal=True)
    assert interrupted.returncode == 0, interrupted.stdout + interrupted.stderr
    assert "Validation bpb:" not in interrupted.stdout
    checkpoint_dir = base_dir / "base_checkpoints" / "terminal-test"
    metadata_path = checkpoint_dir / "meta_000001.json"
    interrupted_meta = json.loads(metadata_path.read_text())
    assert interrupted_meta["optimization_run"]["status"] == "signal_stopped"
    assert not interrupted_meta["optimization_run"]["final_evaluation_complete"]
    original_files = {path.name: path.read_bytes() for path in checkpoint_dir.glob("*000001*.pt")}
    interrupted_labels = json.loads((checkpoint_dir / "labels.json").read_text())
    assert "best" not in interrupted_labels

    # Dataset path and disabled CORE must be inherited before offline preflight.
    resume_args = ["--device-type=cpu", "--attention-backend=sdpa",
                   "--model-tag=terminal-test", "--resume-from-step=1"]
    # Evaluation-only recovery must not read even the next unconsumed Train batch.
    monkeypatch.setenv("NANOCHAT_TEST_NO_TRAIN_READ", "1")
    resumed = _run_training(resume_args, base_dir=base_dir, send_signal=False, offline=True)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert resumed.stdout.count("Validation bpb:") == 1
    completed_meta = json.loads(metadata_path.read_text())
    assert completed_meta["user_config"]["eval_final_only"]
    assert completed_meta["checkpoint_id"] == interrupted_meta["checkpoint_id"]
    assert completed_meta["checkpoint_manifest"] == interrupted_meta["checkpoint_manifest"]
    assert completed_meta["run_identity"] == interrupted_meta["run_identity"]
    assert completed_meta["optimization_run"]["status"] == "complete"
    assert completed_meta["optimization_run"]["final_evaluation_complete"]
    assert completed_meta["optimization_run"]["terminal_work_complete"]
    assert completed_meta["dataloader"] == interrupted_meta["dataloader"]
    labels = json.loads((checkpoint_dir / "labels.json").read_text())
    assert labels["final"] == {"step": 1, "checkpoint_id": interrupted_meta["checkpoint_id"]}
    for name, data in original_files.items():
        assert (checkpoint_dir / name).read_bytes() == data

    # Repeating a completed terminal resume must not consume evaluation RNG or
    # mutate metadata. Replay labels after a crash between metadata completion
    # and label publication, including an improved best candidate.
    interrupted_labels["best"] = {**labels["best"], "value": completed_meta["val_bpb"] + 1.0}
    (checkpoint_dir / "labels.json").write_text(json.dumps(interrupted_labels))
    completed_bytes = metadata_path.read_bytes()
    again = _run_training(resume_args, base_dir=base_dir, send_signal=False, offline=True)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "Validation bpb:" not in again.stdout
    assert metadata_path.read_bytes() == completed_bytes
    repaired_labels = json.loads((checkpoint_dir / "labels.json").read_text())
    assert repaired_labels["best"]["step"] == repaired_labels["final"]["step"] == 1
    assert repaired_labels["best"]["value"] == completed_meta["val_bpb"]


def _periodic_args(data, *, validate, steps, save_every):
    _write_shard(data / "train" / "tiny.parquet", offset=0)
    _write_shard(data / "val" / "tiny.parquet", offset=100)
    return [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=8", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1",
        "--total-batch-size=8", f"--num-iterations={steps}", "--packing-buffer-size=4",
        "--eval-every=1" if validate else "--eval-every=-1", "--eval-tokens=8",
        "--core-metric-every=-1", "--sample-every=-1", f"--save-every={save_every}",
        "--model-tag=periodic", f"--dataset-path={data}",
    ]


def test_logical_flops_budget_prices_length_tail_and_resumes(tmp_path):
    from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE, LOGICAL_FLOPS_ESTIMATE
    from nanochat.tokenizer import get_tokenizer
    from nanochat.training_config import TrainingComputePlan
    from scripts.model_scale import preview_model
    from scripts.training_cli import base_parser

    root = tmp_path / "base"
    tokenizer_dir = root / "tokenizer"
    _make_tokenizer(tokenizer_dir)
    args = _periodic_args(tmp_path / "data", validate=True, steps=4, save_every=1)
    args.remove("--num-iterations=4")
    args.append("--length-warmup=steps:0=3,2=8")
    options = base_parser().parse_args(args)
    model = preview_model(options, get_tokenizer(tokenizer_dir).get_vocab_size(), "float32")
    plan = TrainingComputePlan(model, 8, options.length_warmup, LOGICAL_FLOPS_ESTIMATE)
    target = plan.total_cost(4)
    assert target // plan.update_cost(2) == 3
    args.append(f"--target-flops={target}")
    initial = _run_training([*args, f"--flops-estimate={LOGICAL_FLOPS_ESTIMATE}"],
                            base_dir=root, send_signal=True, profile=False)
    assert initial.returncode == 0, initial.stdout + initial.stderr
    checkpoint = root / "base_checkpoints/periodic"
    first = json.loads((checkpoint / "meta_000001.json").read_bytes())
    assert first["training_schedule"]["num_iterations"] == 4
    assert first["loop_state"]["modeled_training_flops"] == plan.update_cost(0)
    wrong_formula = _run_training(
        [*args, "--resume", f"--flops-estimate={LEGACY_FLOPS_ESTIMATE}"],
        base_dir=root, send_signal=False, profile=False,
    )
    assert wrong_formula.returncode == 2
    assert "--flops-estimate conflicts" in wrong_formula.stderr
    resumed = _run_training([*args, "--resume"], base_dir=root, send_signal=False, profile=False)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    final = json.loads((checkpoint / "meta_000004.json").read_bytes())
    assert final["training_schedule"]["flops_estimate"] == LOGICAL_FLOPS_ESTIMATE
    assert final["training_schedule"]["planned_flops"] == target
    assert final["loop_state"]["modeled_training_flops"] == target


def test_learned_rms_norm_persists_through_base_resume(tmp_path):
    root = tmp_path / "base"
    _make_tokenizer(root / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=True, steps=2, save_every=1)
    fresh = _run_training(
        [*args, "--learned-rms-norm", "--rms-norm-eps=2e-5"],
        base_dir=root, send_signal=True, profile=False,
    )
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr
    checkpoint = root / "base_checkpoints/periodic"
    first = json.loads((checkpoint / "meta_000001.json").read_bytes())
    assert first["model_config"]["learned_rms_norm"] is True
    assert first["model_config"]["rms_norm_eps"] == 2e-5

    conflict = _run_training(
        [*args, "--resume", "--rms-norm-eps=1e-4"],
        base_dir=root, send_signal=False, profile=False,
    )
    assert conflict.returncode == 2
    assert "rms_norm_eps conflicts with the checkpoint architecture" in conflict.stderr
    resumed = _run_training([*args, "--resume"], base_dir=root, send_signal=False, profile=False)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    final = json.loads((checkpoint / "meta_000002.json").read_bytes())
    assert final["model_config_sha256"] == first["model_config_sha256"]
    weights, _, _, _ = load_checkpoint_with_tokenizer(checkpoint, 2, "cpu")
    assert {"final_norm.weight", "transformer.h.0.attn.q_norm.weight"} <= weights.keys()


def test_native_mixing_switches_persist_through_base_resume(tmp_path):
    from nanochat.model_config import parse_model_config

    root = tmp_path / "base"
    _make_tokenizer(root / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=True, steps=2, save_every=1)
    fresh = _run_training([*args, "--smear", "--residual-lambda"],
                          base_dir=root, send_signal=True, profile=False)
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr
    checkpoint = root / "base_checkpoints/periodic"
    first = json.loads((checkpoint / "meta_000001.json").read_bytes())
    config = parse_model_config(first, require_digest=True)
    assert config.smear and config.residual_lambda and not config.backout

    conflict = _run_training([*args, "--resume", "--no-smear"],
                             base_dir=root, send_signal=False, profile=False)
    assert conflict.returncode == 2
    assert "smear conflicts with the checkpoint architecture" in conflict.stderr
    resumed = _run_training([*args, "--resume"], base_dir=root, send_signal=False, profile=False)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    final = json.loads((checkpoint / "meta_000002.json").read_bytes())
    assert final["model_config_sha256"] == first["model_config_sha256"]


@pytest.mark.parametrize("failure", ["validation", "core", "missing", "preview", "exit", "checkpoint", "finalize", "labels"])
def test_base_final_quality_failure_keeps_recoverable_weights(tmp_path, monkeypatch, failure):
    root = tmp_path / "base"
    _make_tokenizer(root / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=True, steps=2, save_every=1)
    args.extend(["--eval-final-only", "--max-seq-len=64", "--total-batch-size=64", "--eval-tokens=64"])
    if failure in ("core", "missing"):
        args.extend(["--core-metric-every=2", "--core-metric-max-per-task=1"])
    if failure == "preview":
        args.append("--sample-every=2")
    monkeypatch.setenv("NANOCHAT_TEST_FINAL_FAILURE", failure)
    failed = _run_training(args, base_dir=root, send_signal=False, profile=False)
    assert failed.returncode != 0, failed.stdout + failed.stderr
    assert "injected" in failed.stderr or failed.returncode == 75, failed.stdout + failed.stderr
    directory = root / "base_checkpoints" / "periodic"
    saved_step = 1 if failure == "checkpoint" else 2
    _, _, saved, _ = load_checkpoint_with_tokenizer(directory, saved_step, "cpu", load_optimizer=True)
    assert saved["step"] == saved_step
    labels = json.loads((directory / "labels.json").read_text())
    assert labels["latest"]["step"] == saved_step and "final" not in labels
    if failure == "checkpoint":
        assert not (directory / "meta_000002.json").exists()
        return
    expected = ("complete" if failure == "labels" else "evaluation_pending" if failure in ("exit", "finalize")
                else "evaluation_failed")
    assert saved["optimization_run"]["status"] == expected
    assert saved["optimization_run"]["updates_complete"] is True
    if failure in ("core", "missing"):
        # Keep the same lightweight CORE callback on retry, returning only a
        # valid result. A real CORE run requires the external benchmark bundle.
        monkeypatch.setenv("NANOCHAT_TEST_FINAL_FAILURE", "core-recovered")
    else:
        monkeypatch.delenv("NANOCHAT_TEST_FINAL_FAILURE")
    prior_artifacts = {path: path.read_bytes() for path in directory.glob("*000002*.pt")}
    monkeypatch.setenv("NANOCHAT_TEST_NO_TRAIN_READ", "1")
    recovered = _run_training([*args, "--resume"], base_dir=root, send_signal=False, profile=False)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert "[BASE] Update " not in recovered.stdout
    assert ("Validation bpb:" in recovered.stdout) == (failure in ("validation", "exit"))
    assert json.loads((directory / "labels.json").read_text())["final"]["checkpoint_id"] == saved["checkpoint_id"]
    assert all(path.read_bytes() == data for path, data in prior_artifacts.items())


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo CPU process group")
def test_base_two_rank_terminal_checkpoint_and_clean_shutdown(tmp_path):
    root = tmp_path / "base"
    _make_tokenizer(root / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=True, steps=2, save_every=1)
    args.extend(["--eval-final-only", "--max-seq-len=64", "--total-batch-size=128", "--eval-tokens=256"])
    parallel = tmp_path / "parallel.json"
    parallel.write_text(json.dumps({"parallel": {"data_parallel": 2, "reducer": "ddp"}}), encoding="utf-8")
    args.append(f"--parallel-config={parallel}")
    env = os.environ | {
        "NANOCHAT_BASE_DIR": str(root), "NANOCHAT_DTYPE": "float32", "NANOCHAT_STRICT_REPLAY": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "WANDB_MODE": "disabled", "NANOCHAT_OFFLINE": "0",
    }
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         "-m", "scripts.base_train", *args], env=env, cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    from nanochat.checkpoint_selection import resolve_checkpoint
    checkpoint = resolve_checkpoint(root / "base_checkpoints", source="base", purpose="initialize",
                                    model_tag="periodic", step=2, optimizer_world_size=2)
    metadata = checkpoint.metadata
    assert metadata["optimizer_ranks"] == [0, 1]
    assert len(metadata["dataloader"]["states"]) == len(metadata["loop_state"]["torch_rng_states"]) == 2
    assert metadata["loop_state"]["cumulative_data_metrics"]["supervised_tokens"] > 0


@pytest.mark.skipif(not dist.is_available(), reason="requires torch.distributed")
def test_finite_base_two_rank_tail_synchronizes_last_actual_batch(tmp_path):
    root, dataset = tmp_path / "base", tmp_path / "data"
    _make_tokenizer(root / "tokenizer")
    args = _periodic_args(dataset, validate=True, steps=6, save_every=1)
    pq.write_table(pa.table({"text": ["abc", "def", "ghi"]}), dataset / "train" / "tiny.parquet",
                   row_group_size=1)
    parallel = tmp_path / "parallel.json"
    parallel.write_text(json.dumps({"parallel": {"data_parallel": 2, "reducer": "ddp"}}), encoding="utf-8")
    policy = tmp_path / "controls.json"
    policy.write_text(json.dumps({"training_budget": {"max_epoch": 1}}), encoding="utf-8")
    args.extend(["--eval-final-only", "--max-seq-len=4", "--total-batch-size=32", "--eval-tokens=16",
                 "--finalize-at-epoch-cap", f"--parallel-config={parallel}"])
    env = os.environ | {
        "NANOCHAT_BASE_DIR": str(root), "NANOCHAT_DTYPE": "float32", "NANOCHAT_STRICT_REPLAY": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "WANDB_MODE": "disabled", "NANOCHAT_OFFLINE": "0",
        "NANOCHAT_TRAINING_OPS": str(policy),
    }
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         "-m", "scripts.base_train", *args], env=env, cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-5000:]
    metadata = json.loads((root / "base_checkpoints/periodic/meta_000001.json").read_text())
    assert metadata["loop_state"]["cumulative_data_metrics"]["supervised_tokens"] == 9
    assert metadata["training_schedule"]["num_iterations"] == 1
    assert metadata["optimization_run"]["final_evaluation_complete"]


def test_base_auto_lr_survives_exit_immediately_after_replayed_validation(tmp_path, monkeypatch):
    full, split = tmp_path / "full", tmp_path / "split"
    for root in (full, split):
        _make_tokenizer(root / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=True, steps=4, save_every=1)
    args.append("--warmup-steps=1")
    config = tmp_path / "ops.json"
    config.write_text(json.dumps({"monitor": {
        "enabled": True, "auto_lr": True, "plateau_patience": 1, "plateau_decay": 0.5,
    }}))
    monkeypatch.delenv("NANOCHAT_OPS_PLAN", raising=False)
    monkeypatch.setenv("NANOCHAT_TRAINING_OPS", str(config))

    def run(root, scores, *, resume=False, signal=False, crash=False):
        monkeypatch.setenv("NANOCHAT_TEST_BPB", scores)
        monkeypatch.setenv("NANOCHAT_TEST_EXIT_AFTER_FINALIZE", "1" if crash else "0")
        flags = [*args, "--resume-from-step=1"] if resume else args
        result = _run_training(flags, base_dir=root, send_signal=signal)
        expected = 75 if crash else 130 if signal else 0
        assert result.returncode == expected, result.stdout + result.stderr

    def load(root, step):
        return load_checkpoint_with_tokenizer(
            root / "base_checkpoints" / "periodic", step, torch.device("cpu"), load_optimizer=True,
        )

    # Worsening BPB halves the LR at each periodic evaluation, never at the final one.
    run(full, "1,2,3,4,5")
    run(split, "1", signal=True)
    before = load(split, 1)[2]
    assert before["optimization_run"]["status"] == "signal_stopped"
    assert before["monitor_state"]["reductions"] == 0
    run(split, "2", resume=True, crash=True)
    after = load(split, 1)[2]
    assert after["checkpoint_id"] == before["checkpoint_id"]
    assert after["optimization_run"]["quality_work_complete"]
    assert after["monitor_state"]["lr_factor"] == 0.5
    run(split, "3,4,5", resume=True)
    for step in range(1, 5):
        weights, optimizer, meta, _ = load(split, step)
        ref_weights, ref_optimizer, ref_meta, _ = load(full, step)
        _assert_same_state(weights, ref_weights)
        _assert_same_state(optimizer, ref_optimizer)
        _assert_trajectory_state(meta, ref_meta)
        monitor, reference = meta["monitor_state"], ref_meta["monitor_state"]
        assert monitor["last_validation"] == reference["last_validation"] == step
        assert monitor["reductions"] == reference["reductions"] == min(step, 3)
        assert monitor["lr_factor"] == reference["lr_factor"] == 0.5 ** min(step, 3)


@pytest.mark.parametrize("validate", [True, False])
def test_periodic_resume_best_and_budget(tmp_path, monkeypatch, validate):
    base = tmp_path / "base"
    _make_tokenizer(base / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=validate, steps=2, save_every=-1)
    args.extend(["--gpu-budget-hours=1", "--budget-expected-step-seconds=1"])
    monkeypatch.setenv("NANOCHAT_TEST_BPB", "3")
    stopped = _run_training(args, base_dir=base, send_signal=True)
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    directory = base / "base_checkpoints" / "periodic"
    path = directory / "meta_000001.json"
    before = json.loads(path.read_text())
    monkeypatch.setenv("NANOCHAT_TEST_BPB", "1,2")
    resumed = _run_training([*args, "--resume-from-step=1"], base_dir=base, send_signal=False)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    ledger = json.loads((directory / "budget_ledger.json").read_text())
    final = json.loads((directory / "meta_000002.json").read_text())
    for record in (ledger, final["optimization_run"]):
        assert record["status"] == "complete"
        assert record["eligible_for_full_schedule_ranking"] is validate
        assert record["final_evaluation_complete"] is validate
    labels = json.loads((directory / "labels.json").read_text())
    assert labels["latest"]["step"] == 2
    assert ("final" in labels) is validate
    assert ("best" in labels) is validate
    if validate:
        assert labels["final"]["step"] == 2
        after = json.loads(path.read_text())
        assert after["checkpoint_id"] == before["checkpoint_id"] == labels["best"]["checkpoint_id"]
        assert after["best_validation_metric"]["value"] == labels["best"]["value"] == 1
        assert after["optimization_run"]["status"] == "in_progress"
        assert not after["optimization_run"]["eligible_for_full_schedule_ranking"]
        assert final["loop_state"]["min_val_bpb"] == 1
        assert final["val_bpb"] == 2
