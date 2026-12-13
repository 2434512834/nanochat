"""Run the real Base entry point against isolated data and checkpoint paths."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN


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
sys.argv = ['scripts.base_train', *sys.argv[1:]]
runpy.run_module('scripts.base_train', run_name='__main__')
"""


def _make_tokenizer(directory):
    ranks = {bytes([byte]): byte for byte in range(256)}
    specials = {name: 256 + index for index, name in enumerate(SPECIAL_TOKENS)}
    encoding = tiktoken.Encoding(
        "base-signal-integration", pat_str=SPLIT_PATTERN,
        mergeable_ranks=ranks, special_tokens=specials,
    )
    RustBPETokenizer(encoding, "<|bos|>").save(directory)


def _write_shard(path, *, offset):
    path.parent.mkdir(parents=True)
    texts = [f"training example {offset + index} has enough ordinary characters"
             for index in range(16)]
    pq.write_table(pa.table({"text": texts}), path, row_group_size=4)


def _run_training(args, *, base_dir, send_signal):
    env = os.environ.copy()
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(name, None)
    env.update(
        NANOCHAT_BASE_DIR=str(base_dir), NANOCHAT_DTYPE="float32",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_MODE="disabled",
        NANOCHAT_TEST_SIGNAL_AFTER_UPDATE="1" if send_signal else "0",
    )
    return subprocess.run(
        [sys.executable, "-c", _RUN_BASE, *args], cwd=Path(__file__).resolve().parents[1],
        env=env, capture_output=True, text=True, timeout=180,
    )


def _events(directory):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text(
        encoding="utf-8",
    ).splitlines()]


def test_base_sigterm_saves_one_boundary_then_resumes_same_two_step_plan(tmp_path):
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

    interrupted = _run_training(args, base_dir=base_dir, send_signal=True)
    assert interrupted.returncode == 0, interrupted.stdout + interrupted.stderr
    checkpoint_dir = base_dir / "base_checkpoints" / "signal-test"
    assert sorted(path.name for path in checkpoint_dir.glob("meta_*.json")) == ["meta_000001.json"]
    first_metadata = json.loads((checkpoint_dir / "meta_000001.json").read_text(encoding="utf-8"))
    assert first_metadata["optimization_run"]["status"] == "signal_stopped"
    assert first_metadata["training_schedule"]["num_iterations"] == 2
    assert first_metadata["training_policy"]["max_grad_norm"] == 0.1
    assert first_metadata["checkpoint_format_version"] == 2
    _, first_optimizer, restored_meta, _ = load_checkpoint_with_tokenizer(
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

    resumed = _run_training([*args, "--resume-from-step=1"], base_dir=base_dir, send_signal=False)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert sorted(path.name for path in checkpoint_dir.glob("meta_*.json")) == [
        "meta_000001.json", "meta_000002.json",
    ]
    final_metadata = json.loads((checkpoint_dir / "meta_000002.json").read_text(encoding="utf-8"))
    assert final_metadata["optimization_run"]["status"] == "complete"
    assert final_metadata["training_schedule"]["num_iterations"] == 2
    assert final_metadata["training_policy"]["max_grad_norm"] == 0.1
    final_identity = final_metadata["run_identity"]
    assert final_identity["run_id"] == first_identity["run_id"]
    assert final_identity["attempt_id"] != first_identity["attempt_id"]
    second_attempt = checkpoint_dir / "run_records" / final_identity["run_id"] / final_identity["attempt_id"]
    second_events = _events(second_attempt)
    assert [(event["event"], event["step"]) for event in second_events
            if event["event"] in {"resumed", "update", "checkpoint", "finished"}] == [
                ("resumed", 1), ("update", 2), ("checkpoint", 2), ("finished", 2),
            ]
    final_weights, final_optimizer, final_meta, _ = load_checkpoint_with_tokenizer(
        checkpoint_dir, 2, torch.device("cpu"), load_optimizer=True,
    )
    assert final_optimizer is not None
    assert final_meta["checkpoint_file_integrity"] == "sha256_model_and_optimizer"

    # The uninterrupted reference has the same N=2 schedule, seed, data and
    # optimizer policy. Stopping after K=1 must replay that exact trajectory.
    reference_base = tmp_path / "reference"
    _make_tokenizer(reference_base / "tokenizer")
    reference = _run_training(args, base_dir=reference_base, send_signal=False)
    assert reference.returncode == 0, reference.stdout + reference.stderr
    reference_dir = reference_base / "base_checkpoints" / "signal-test"
    reference_weights, reference_optimizer, reference_meta, _ = load_checkpoint_with_tokenizer(
        reference_dir, 2, torch.device("cpu"), load_optimizer=True,
    )
    assert reference_optimizer is not None
    assert reference_meta["training_schedule"] == final_meta["training_schedule"]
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
