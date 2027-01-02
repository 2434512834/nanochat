"""Opt-in, process-level proof that SFT resumes the same update trajectory."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.checkpoint_manager import (
    CheckpointError, find_last_step, load_checkpoint_with_tokenizer, load_optimizer_checkpoint, save_checkpoint,
)
from nanochat.gpt import GPT, GPTConfig
from training_fixtures import make_tokenizer


_RUN_SFT = """
import os
import runpy
import sys
import torch

torch.compile = lambda model=None, **kwargs: (lambda fn: fn) if model is None else model
if os.environ.get("SFT_FAIL_EVAL") == "1":
    from eval import loss_eval
    def fail_validation(*args, **kwargs):
        raise RuntimeError("injected final SFT validation failure")
    loss_eval.evaluate_sft_metrics = fail_validation
if os.environ.get("SFT_TERM_AFTER_STEP_ONE") == "1":
    import signal
    from nanochat.run_identity import RunRecorder
    original_log = RunRecorder.log
    def signal_after_update(self, event, **fields):
        original_log(self, event, **fields)
        if event == "update" and fields["step"] == 1:
            os.kill(os.getpid(), signal.SIGTERM)
    RunRecorder.log = signal_after_update
if os.environ.get('SFT_CRASH_AFTER_STEP_ONE') == '1':
    import nanochat.checkpoint_manager as manager
    original_save = manager.save_checkpoint
    def crash_after_save(directory, step, *args, **kwargs):
        original_save(directory, step, *args, **kwargs)
        if 'chatsft_checkpoints' in str(directory) and step == 1:
            os._exit(75)
    manager.save_checkpoint = crash_after_save
sys.argv = ['scripts.chat_sft', *sys.argv[1:]]
runpy.run_module('scripts.chat_sft', run_name='__main__')
"""


def _run(args, root, *, crash=False, terminate=False, fail_evaluation=False):
    # These tests deliberately seed tiny synthetic models at step zero.
    if "--model-step=0" in args:
        args = [*args, "--diagnostic-init"]
    environment = os.environ.copy()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        environment.pop(key, None)
    environment.update(
        NANOCHAT_BASE_DIR=str(root), NANOCHAT_RUN_ID="a" * 32,
        NANOCHAT_DTYPE="float32", NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_MODE="disabled",
        SFT_CRASH_AFTER_STEP_ONE="1" if crash else "0",
        SFT_TERM_AFTER_STEP_ONE="1" if terminate else "0",
        SFT_FAIL_EVAL="1" if fail_evaluation else "0",
    )
    return subprocess.run(
        [sys.executable, "-c", _RUN_SFT, *args],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, timeout=180,
    )


def _updates(root):
    directory = root / "chatsft_checkpoints" / "trajectory" / "run_records"
    events = []
    for path in directory.glob("*/*/events.jsonl"):
        events.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    updates = [row for row in events if row["event"] == "update"]
    for row in updates:
        assert row["lm_head_supervised_positions"] == row["valid_targets"]
        assert row["lm_head_projection_positions"] >= row["valid_targets"]
        assert row["lm_head_projection_width"] > 0 and row["lm_head_matmul_flops"] > 0
    return sorted(
        [(row["step"], row["valid_targets"], row["loss_nats_sum"],
          row["committed_examples"], row["committed_targets"],
          row["lm_head_sparse_microbatches"], row["lm_head_dense_microbatches"])
         for row in updates],
    )


def _assert_identical(actual, reference):
    if isinstance(actual, torch.Tensor):
        assert isinstance(reference, torch.Tensor)
        assert actual.dtype == reference.dtype
        assert torch.equal(actual, reference)
    elif isinstance(actual, dict):
        assert isinstance(reference, dict) and actual.keys() == reference.keys()
        for key in actual:
            _assert_identical(actual[key], reference[key])
    elif isinstance(actual, (list, tuple)):
        assert type(actual) is type(reference) and len(actual) == len(reference)
        for item, peer in zip(actual, reference):
            _assert_identical(item, peer)
    else:
        assert actual == reference


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 required")
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_bf16_sft_adamw_epsilon_is_checkpointed_and_replayed(tmp_path, fp8):
    if fp8 and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 requires SM 8.9 or newer")
    args, continuous, restarted = _prepare_run(tmp_path, False, width=128 if fp8 else 64)
    args = [arg for arg in args if not arg.startswith("--device-type=")]
    args += ["--device-type=cuda", "--compute-dtype=bfloat16", "--fp32-matmul-mode=strict"]
    if fp8:
        args.append("--fp8")
    result = _run(args, continuous)
    assert result.returncode == 0, result.stdout + result.stderr
    result = _run(args, restarted, crash=True)
    assert result.returncode == 75, result.stdout + result.stderr
    args = [arg for arg in args if not arg.startswith("--model-step=") and arg != "--fp8"]
    if fp8:
        conflict = _run([*args, "--resume", "--resume-step=1", "--no-fp8"], restarted)
        assert conflict.returncode == 2 and "conflicts with the SFT checkpoint" in conflict.stderr
    result = _run([*args, "--resume", "--resume-step=1"], restarted)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _updates(continuous) == _updates(restarted)
    checkpoints = Path("chatsft_checkpoints") / "trajectory"
    for step in (1, 2):
        candidate, optimizer, metadata, _ = load_checkpoint_with_tokenizer(
            restarted / checkpoints, step, torch.device("cpu"), load_optimizer=True)
        reference, reference_optimizer, _, _ = load_checkpoint_with_tokenizer(
            continuous / checkpoints, step, torch.device("cpu"), load_optimizer=True)
        assert {group["eps"] for group in optimizer["param_groups"] if group["kind"] == "adamw"} == {1e-8}
        assert {group["eps"] for group in metadata["sft_resume"]["optimizer_groups"] if group["kind"] == "adamw"} == {1e-8}
        assert metadata["precision_report"]["fp8_enabled"] is fp8
        assert (metadata["precision_report"]["actual_linear_fp8_count"] > 0) is fp8
        assert metadata["sft_resume"]["config"].get("fp8_recipe") == ("tensorwise" if fp8 else None)
        _assert_identical(candidate, reference)
        _assert_identical(optimizer, reference_optimizer)


def _prepare_run(tmp_path, dsa, splits=("train", "val"), *, attention_dropout=0.0, experts=0, width=64):
    tokenizer = make_tokenizer(merges=False)
    config = GPTConfig(
        sequence_len=64, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
        n_head=1, n_kv_head=1, n_embd=width, ffn_hidden_dim=128,
        window_pattern="L", embedding_precision="C", compute_dtype="float32",
        attention_dropout=attention_dropout,
        dsa_top_k=128 if dsa else None, dsa_score_gap=4 if dsa else None,
        experts=experts, expert_top_k=2 if experts else 1, router_bias_rate=.01 if experts else 0.,
    )
    torch.manual_seed(142)
    model = GPT(config)
    model.init_weights()
    reference_root = tmp_path / "continuous"
    resumed_root = tmp_path / "resumed"
    base_dir = reference_root / "base_checkpoints" / "trajectory"
    save_checkpoint(
        base_dir, 0, model.state_dict(), None,
        {"model_config": asdict(config), "user_config": {"unembedding_lr": 0.004},
         "base_lr_scale": 0.03125, "training_schedule": {"total_batch_size": 512}}, tokenizer=tokenizer,
    )
    shutil.copytree(base_dir, resumed_root / "base_checkpoints" / "trajectory")
    dataset = tmp_path / "data"
    for split in splits:
        folder = dataset / split
        folder.mkdir(parents=True)
        prefix = {"train": "", "val": "v", "test": "held out "}[split]
        rows = [{"text": f"{split} text {index}",
                 "turns": [f"{prefix}question {index}", f"{prefix}answer {index} and enough words"]}
                for index in range(16)]
        pq.write_table(pa.Table.from_pylist(rows), folder / "tiny.parquet", row_group_size=4)

    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--model-tag=trajectory",
        "--model-step=0", f"--sft-dataset-path={dataset}",
        "--max-seq-len=64", "--device-batch-size=1", "--total-batch-size=64",
        "--num-iterations=2", "--eval-every=-1", "--eval-tokens=64", "--timing-warmup-steps=0",
        "--chatcore-every=-1", "--save-every=1", "--load-optimizer=0",
        "--sparse-lm-head-capacity=32",
        "--min-val-examples=1", "--min-val-targets=1",
        "--min-val-task-examples=1", "--sft-shuffle-seed=23",
    ]
    return args, reference_root, resumed_root


_SFT_EXPERT_PLACEMENT = """
import json
import os
from pathlib import Path
from nanochat.gpt import GPT

assign = GPT.load_state_dict

def observe_assign(model, weights, *args, **kwargs):
    if model.config.experts and kwargs.get("assign") and all(p.is_meta for p in model.parameters()):
        trace = Path(os.environ["SFT_EP_TRACE"]) / f"rank{os.environ['RANK']}.json"
        owned = [len(block.mlp.experts) for block in model.transformer.h if hasattr(block.mlp, "experts")]
        keys = [key for key in weights if ".mlp.experts." in key]
        trace.write_text(json.dumps({"owned": owned, "keys": keys}), encoding="utf-8")
    return assign(model, weights, *args, **kwargs)

GPT.load_state_dict = observe_assign
"""


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_expert_parallel_sft_assigns_only_local_weights(tmp_path):
    args, root, _ = _prepare_run(tmp_path, False, experts=4)
    replaced = ("--total-batch-size=", "--eval-tokens=", "--sparse-lm-head-capacity=", "--model-step=")
    args = [arg for arg in args if not arg.startswith(replaced)]
    args += ["--total-batch-size=128", "--eval-tokens=128", "--expert-parallel", "--execution-mode=eager"]
    wrapper = tmp_path / "sft_placement.py"
    wrapper.write_text(_SFT_EXPERT_PLACEMENT + _RUN_SFT, encoding="utf-8")
    repo = Path(__file__).resolve().parents[1]
    for name, launch in (("initialize", ["--model-step=0", "--diagnostic-init"]),
                         ("resume", ["--resume-step=2"])):
        trace = tmp_path / name
        trace.mkdir()
        env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1",
                   WANDB_MODE="disabled", SFT_EP_TRACE=str(trace), OMP_NUM_THREADS="1",
                   TORCH_COMPILE_DISABLE="1", PYTHONPATH=os.pathsep.join(
                       filter(None, (str(repo), os.environ.get("PYTHONPATH")))))
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                   str(wrapper), *args, *launch]
        log = trace / "sft.log"
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.run(command, env=env, cwd=repo, stdout=output, stderr=subprocess.STDOUT, timeout=150)
        for rank in range(2):
            receipt = trace / f"rank{rank}.json"
            assert receipt.is_file(), log.read_text(encoding="utf-8")[-10000:]
            observed = json.loads(receipt.read_text(encoding="utf-8"))
            assert observed["owned"] == [2]
            assert {key.split(".experts.")[-1].split(".")[0] for key in observed["keys"]} == {"0", "1"}
        assert process.returncode == 0, log.read_text(encoding="utf-8")[-10000:]


def train_verified_base_parent(root, tag, tokenizer, monkeypatch):
    from test_base_signal_resume import _run_training, _write_shard

    tokenizer.save(root / "tokenizer")
    data = root / "base-data"
    for split, offset in (("train", 0), ("val", 100), ("test", 200)):
        _write_shard(data / split / "tiny.parquet", offset=offset)
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=2", "--aspect-ratio=64", "--head-dim=32",
        "--attention=gqa-2", "--window-pattern=L", "--embedding-precision=C", "--max-seq-len=128",
        "--device-batch-size=1", "--total-batch-size=128", "--num-iterations=1", "--model-seed=42",
        "--eval-every=1", "--eval-final-only", "--eval-tokens=128", "--core-metric-every=-1", "--sample-every=-1",
        f"--model-tag={tag}", f"--dataset-path={data}",
    ]
    with monkeypatch.context() as environment:
        for name in ("NANOCHAT_TRAINING_OPS", "NANOCHAT_OPS_PLAN"):
            environment.delenv(name, raising=False)
        result = _run_training(args, base_dir=root, send_signal=False, offline=True, profile=False)
    assert result.returncode == 0, result.stdout + result.stderr
    directory = root / "base_checkpoints" / tag
    weights, _, meta, _ = load_checkpoint_with_tokenizer(directory, 1, "cpu")
    return {"family": "base", "dir": str(directory), "step": 1, "checkpoint_id": meta["checkpoint_id"]}, weights


@pytest.mark.parametrize("tail", [["why?"], ["why?", "long answer " * 10]],
                         ids=["unanswered-user", "cropped-complete-pair"])
def test_rendered_tail_cannot_leak_into_validation(tmp_path, tail):
    from scripts.pretraining_audit import check_lccc_splits
    args, root, _ = _prepare_run(tmp_path, False, ("train", "val", "test"))
    directory = root / "base_checkpoints" / "trajectory"
    tokenizer = load_checkpoint_with_tokenizer(directory, 0, torch.device("cpu"), load_optimizer=False)[3]
    data = tmp_path / "data"
    check_lccc_splits(data, tokenizer, 64)
    shard = data / "train" / "tiny.parquet"
    rows = pq.read_table(shard).to_pylist()
    rows[0]["turns"] = ["vquestion 0", "vanswer 0 and enough words", *tail]
    pq.write_table(pa.Table.from_pylist(rows), shard, row_group_size=4)
    with pytest.raises(ValueError, match="rendered SFT overlap"):
        check_lccc_splits(data, tokenizer, 64)
    result = _run(args, root)
    assert result.returncode != 0 and "Validation leakage: shared prompt" in result.stderr
    assert not list(root.glob("chatsft_checkpoints/*/model_*.pt"))


@pytest.mark.parametrize("change", ["token", "mask", "region", "order"])
def test_sft_changed_pending_token_rejects_resume_before_next_update(tmp_path, change):
    from nanochat.supervised_loss import REGION_IDS, valid_region_ids

    args, _, root = _prepare_run(tmp_path, False)
    args = [arg for arg in args if not arg.startswith("--eval-every=")] + ["--eval-every=1"]
    result = _run(args, root, crash=True)
    assert result.returncode == 75, result.stdout + result.stderr
    directory = root / "chatsft_checkpoints" / "trajectory"
    assert find_last_step(directory, purpose="resume") == 1
    path = directory / "meta_000001.json"
    metadata = json.loads(path.read_text())
    rows = metadata["sft_resume"]["rank_states"][0]["packer"]["buffer"]
    # Keep every row locally valid and preserve target counts and the data fingerprint.
    _, _, ids, mask, regions = max(rows, key=lambda entry: len(entry[2]))
    supervised = mask.index(1)
    if change == "token":
        ids[supervised] ^= 1
    elif change == "mask":
        ignored = mask.index(0, 1)  # Keep BOS unsupervised.
        for values in (mask, regions):
            values[supervised], values[ignored] = values[ignored], values[supervised]
    elif change == "region":
        current = regions[supervised]
        regions[supervised] = REGION_IDS["answer"] if current != REGION_IDS["answer"] else REGION_IDS["general"]
    else:
        assert rows[0][:2] != rows[1][:2]
        rows[0], rows[1] = rows[1], rows[0]
    assert valid_region_ids(mask, regions)
    path.write_text(json.dumps(metadata))

    assert find_last_step(directory, purpose="model") == 1
    assert find_last_step(directory, purpose="resume") == 0
    load_checkpoint_with_tokenizer(directory, 1, "cpu", load_optimizer=False)
    with pytest.raises(CheckpointError, match="SFT packer replay"):
        load_checkpoint_with_tokenizer(directory, 1, "cpu", load_optimizer=True)
    with pytest.raises(CheckpointError, match="SFT packer replay"):
        load_optimizer_checkpoint(directory, 1, "cpu")
    resume = [arg for arg in args if not arg.startswith("--model-step=")]
    before = _updates(root)
    result = _run([*resume, "--resume-step=1"], root)
    assert result.returncode != 0 and "SFT packer replay" in result.stderr, result.stdout + result.stderr
    assert _updates(root) == before
    assert not (directory / "meta_000002.json").exists()


@pytest.mark.parametrize("trim", [False, True])
def test_sft_step_zero_resume_keeps_auto_selected_tag_and_dropout_stream(tmp_path, trim):
    args, continuous, resumed = _prepare_run(tmp_path, False, attention_dropout=0.2)
    args = [arg for arg in args if not arg.startswith(("--model-tag=", "--eval-every="))]
    args.append("--init-model-tag=trajectory")
    args.append("--eval-every=1")  # First eligible validation publishes step zero.
    if trim:
        args.append("--sft-eval-trim-padding")
    result = _run(args, continuous)
    assert result.returncode == 0, result.stdout + result.stderr

    checkpoint = Path("chatsft_checkpoints") / "trajectory"
    source, target = continuous / checkpoint, resumed / checkpoint
    boundary = json.loads((source / "meta_000000.json").read_text())
    assert boundary["user_config"]["model_tag"] == "trajectory"
    assert boundary["sft_resume"]["config"].get("sft_eval_trim_padding", False) is trim
    rng = boundary["sft_resume"]["rank_states"][0]["rng"]
    seed = boundary["sft_resume"]["config"]["sft_shuffle_seed"]
    assert rng["torch_cpu"] == torch.Generator().manual_seed(seed).get_state().tolist()

    # Replay exactly the published boundary in a separate process and directory.
    shutil.copytree(source / "tokenizers", target / "tokenizers")
    for path in source.glob("*_000000*"):
        shutil.copy2(path, target / path.name)
    resume_args = [arg for arg in args if not arg.startswith(("--model-step=", "--init-model-tag="))
                   and arg != "--sft-eval-trim-padding"]
    if trim:
        conflict = _run([*resume_args, "--resume-step=0", "--no-sft-eval-trim-padding"], resumed)
        assert conflict.returncode != 0
        assert "--sft-eval-trim-padding conflicts" in conflict.stdout + conflict.stderr
    result = _run([*resume_args, "--resume-step=0"], resumed)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (resumed / "chatsft_checkpoints" / "d1").exists()
    assert (target / "sft_eval_000002.json").is_file()
    assert len(_updates(continuous)) == 2
    assert _updates(resumed) == _updates(continuous)
    for step in (1, 2):
        reference, actual = [
            load_checkpoint_with_tokenizer(path, step, torch.device("cpu"), load_optimizer=True)
            for path in (source, target)
        ]
        _assert_identical(actual[0], reference[0])
        _assert_identical(actual[1], reference[1])
        _assert_identical(actual[2]["sft_resume"]["rank_states"], reference[2]["sft_resume"]["rank_states"])
        assert actual[2]["sft_eval_protocol"].get("trim_padding", False) is trim


@pytest.mark.parametrize("trim", [False, True])
def test_token_weighted_final_test_scores_region_batches(tmp_path, trim):
    args, root, diagnostic = _prepare_run(tmp_path, False, ("train", "val", "test"))
    if trim:
        args = [*args, "--sft-eval-trim-padding"]
    result = _run(args + ["--loss-mode=token_weighted", "--region-loss-weight=answer=2",
                          "--sft-test-tokens=64"], root)
    assert result.returncode == 0, result.stdout + result.stderr
    saved = root / "chatsft_checkpoints" / "trajectory"
    report = json.loads((saved / "sft_eval_000002.json").read_text())
    assert report["test"]["valid_targets"] != report["validation"]["valid_targets"]
    for split in ("validation", "test"):
        assert report[split]["valid_targets"] > 0
        assert report[split]["weighted_loss"] > 0
        assert report[split]["assistant_end_count"] > 0
        assert "content_token_accuracy" not in report[split]

    result = _run(args + ["--loss-mode=token_weighted", "--region-loss-weight=answer=2",
                          "--sft-test-tokens=64", "--sft-content-accuracy"], diagnostic)
    assert result.returncode == 0, result.stdout + result.stderr
    other = diagnostic / "chatsft_checkpoints" / "trajectory"
    scored = json.loads((other / "sft_eval_000002.json").read_text())
    for split in ("validation", "test"):
        assert scored[split]["content_token_count"] > 0
        assert scored[split]["content_span_count"] > 0
        assert {k: v for k, v in scored[split].items() if not k.startswith("content_")} == report[split]
    assert _updates(root) == _updates(diagnostic)
    states = [load_checkpoint_with_tokenizer(path, 2, torch.device("cpu"), load_optimizer=True)
              for path in (saved, other)]
    for _, _, meta, _ in states:
        assert meta["sft_resume"]["config"].get("sft_eval_trim_padding", False) is trim
    for index in (0, 1):
        _assert_identical(states[0][index], states[1][index])


@pytest.mark.skipif(os.environ.get("NANOCHAT_RUN_SFT_TRAJECTORY") != "1",
                    reason="opt-in process comparison; run with NANOCHAT_RUN_SFT_TRAJECTORY=1")
@pytest.mark.parametrize("termination,trim_padding,dsa", [
    ("crash", False, False), ("sigterm", False, False), ("crash", True, False), ("crash", False, True)])
def test_sft_uninterrupted_and_process_resumed_two_updates_are_identical(tmp_path, termination, trim_padding, dsa):
    args, reference_root, resumed_root = _prepare_run(tmp_path, dsa)
    base_dir = reference_root / "base_checkpoints" / "trajectory"
    dataset = tmp_path / "data"
    if trim_padding:
        args.append("--sft-eval-trim-padding")
    profile_args = ([f"--train-profile-dir={tmp_path / 'profile'}", "--train-profile-steps=1",
                     "--profile-compile"] if termination == "sigterm" else [])
    reference = _run([*args, *profile_args], reference_root)
    assert reference.returncode == 0, reference.stdout + reference.stderr
    if termination == "sigterm":
        summary_path, = (tmp_path / "profile").glob("*/rank0/summary.json")
        summary = json.loads(summary_path.read_text())
        assert summary["measured_updates"] == 1 and summary["trace_saved"]
        assert summary["step_seconds_p95"] >= summary["step_seconds_p50"] > 0
        assert summary["global_targets_per_rank_second"] > 0
        trace = json.loads(summary_path.with_name("trace.json").read_text())
        names = {event["name"] for event in trace["traceEvents"] if "name" in event}
        assert {"nanochat.data.packing", "nanochat.data.h2d", "nanochat.data.next_batch",
                "nanochat.train.forward", "nanochat.train.backward",
                "nanochat.train.optimizer_and_communication"} <= names
        args = ["--save-every=0" if arg.startswith("--save-every=") else arg for arg in args]
        interrupted = _run(args, resumed_root, terminate=True)
        assert interrupted.returncode == 0, interrupted.stdout + interrupted.stderr
        stops = [json.loads(line) for path in resumed_root.rglob("events.jsonl")
                 for line in path.read_text(encoding="utf-8").splitlines()]
        assert [(row["step"], row["status"]) for row in stops
                if row["event"] == "finished"] == [(1, "signal_stopped")]
    else:
        interrupted = _run(args, resumed_root, crash=True)
        assert interrupted.returncode == 75, interrupted.stdout + interrupted.stderr
    resume_args = [value for value in args if not value.startswith("--model-step=")]
    continued = _run([*resume_args, "--resume", "--resume-step=1"], resumed_root)
    assert continued.returncode == 0, continued.stdout + continued.stderr


    updates = _updates(reference_root)
    events = [json.loads(line) for path in reference_root.rglob("events.jsonl")
              for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(row["lr_progress"], row["completed_progress"]) for row in events
            if row["event"] == "update"] == [(0.0, 0.5), (0.5, 1.0)]
    steady = [row["metrics"] for row in events if row["event"] == "steady_training"][-1]
    assert steady["train/run_steady_steps"] == 2
    assert steady["train/run_steady_supervised_tok_per_sec"] > 0
    assert updates == _updates(resumed_root)
    assert all(sparse == 1 and dense == 0 for *_, sparse, dense in updates)
    checkpoint = Path("chatsft_checkpoints") / "trajectory"
    for run_root in (reference_root, resumed_root):
        saved = run_root / checkpoint
        metadata = json.loads((saved / "meta_000002.json").read_text())
        if dsa:
            assert metadata["model_config"]["dsa_backward"] == "visible"
        assert metadata["sft_resume"]["total_training_time"] > 0
        report = json.loads((saved / "sft_eval_000002.json").read_text())
        assert metadata["sft_final_eval_pending"] is True
        assert report["checkpoint_id"] == metadata["checkpoint_id"]
        assert report["validation"]["valid_targets"] > 0
        groups = metadata["sft_resume"]["optimizer_groups"]
        # Inherit the configured Base peak after model-width and batch scaling.
        assert groups[0]["initial_lr"] == pytest.approx(0.004 * (64 / 768) ** -0.5 * 0.03125)
        assert all(group["weight_decay"] == 0.0 for group in groups)
    for step in (1, 2):
        actual_model, actual_optimizer, actual_meta, _ = load_checkpoint_with_tokenizer(
            resumed_root / checkpoint, step, torch.device("cpu"), load_optimizer=True,
        )
        reference_model, reference_optimizer, reference_meta, _ = load_checkpoint_with_tokenizer(
            reference_root / checkpoint, step, torch.device("cpu"), load_optimizer=True,
        )
        _assert_identical(actual_model, reference_model)
        _assert_identical(actual_optimizer, reference_optimizer)
        actual_state = actual_meta["sft_resume"]
        reference_state = reference_meta["sft_resume"]
        assert actual_state["rank_states"] == reference_state["rank_states"]
        for key in ("step", "committed_examples", "committed_targets",
                    "processed_input_tokens", "smooth_train_loss", "early_stop_state"):
            assert actual_state[key] == reference_state[key]

    if termination == "sigterm":
        return
    # Each example fills its own row. The final fetch must account for the
    # rejected tail before the regular step-2 save.
    epoch_root = tmp_path / "full-epoch"
    shutil.copytree(base_dir, epoch_root / "base_checkpoints" / "trajectory")
    pq.write_table(pa.Table.from_pylist([
        {"text": f"row {index}", "turns": ["q" * 27, f"answer number {index}"]}
        for index in range(2)
    ] + [
        {"text": "invalid rejected tail", "turns": ["unanswered question"]},
    ]), dataset / "train" / "tiny.parquet")
    epoch_args = [arg for arg in args if not arg.startswith("--num-iterations=")] + ["--num-iterations=-1"]
    epoch = _run(epoch_args, epoch_root)
    assert epoch.returncode == 0, epoch.stdout + epoch.stderr
    saved = epoch_root / checkpoint
    final_meta = json.loads((saved / "meta_000002.json").read_text())
    assert final_meta["sft_final_eval_pending"] is True
    assert final_meta["sft_final_eval_required"] is True
    assert final_meta["sft_resume"]["epoch_exhausted"] is True
    assert final_meta["sft_coverage"]["rejected_examples"] == 1
    final_report = saved / "sft_eval_000002.json"
    assert json.loads(final_report.read_text())["checkpoint_id"] == final_meta["checkpoint_id"]
    final_report.unlink()
    recover_args = [arg for arg in epoch_args if not arg.startswith("--model-step=")]
    recovered = _run([*recover_args, "--resume-step=2"], epoch_root)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads(final_report.read_text())["checkpoint_id"] == final_meta["checkpoint_id"]


@pytest.mark.parametrize("fail_evaluation", [False, True])
def test_sft_terminal_qualification_controls_exit_and_retains_weights(tmp_path, fail_evaluation):
    args, root, _ = _prepare_run(tmp_path, False)
    if not fail_evaluation:
        args = [arg for arg in args if not arg.startswith("--min-val-targets=")]
        args.append("--min-val-targets=50")
    result = _run(args, root, fail_evaluation=fail_evaluation)
    expected_status = "evaluation_failed" if fail_evaluation else "evaluation_unqualified"
    assert result.returncode == (1 if fail_evaluation else 2), result.stdout + result.stderr
    if not fail_evaluation:
        assert "Minimum validation bpb: unavailable" in result.stdout

    directory = root / "chatsft_checkpoints" / "trajectory"
    report = directory / "sft_eval_000002.json"
    latest = json.loads((directory / "labels.json").read_bytes())
    assert latest["latest"]["step"] == 2
    assert "final" not in latest
    assert json.loads(report.read_bytes())["status"] == expected_status
    assert find_last_step(directory, purpose="resume") == 2
    before = load_checkpoint_with_tokenizer(directory, 2, "cpu", load_optimizer=True)
    updates = _updates(root)

    resume = [arg for arg in args if not arg.startswith("--model-step=")]
    retried = _run([*resume, "--resume-step=2"], root)
    assert retried.returncode == (0 if fail_evaluation else 2), retried.stdout + retried.stderr
    assert json.loads(report.read_bytes())["status"] == ("complete" if fail_evaluation else expected_status)
    assert _updates(root) == updates
    after = load_checkpoint_with_tokenizer(directory, 2, "cpu", load_optimizer=True)
    for index in (0, 1, 2):
        _assert_identical(before[index], after[index])


def test_public_mixture_admission_removes_only_held_out_duplicates(tmp_path):
    from nanochat.task_cache_integrity import file_sha256
    import numpy as np

    def cache(repo, subset, split, rows):
        directory = tmp_path / "task_data" / repo.replace("/", "--") / subset / split
        directory.mkdir(parents=True)
        path = directory / "00000.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        (directory / "manifest.json").write_text(json.dumps({
            "cache_version": 1, "repo_id": repo, "subset": subset, "split": split, "files": [path.name],
            "integrity": {path.name: {"size": path.stat().st_size, "sha256": file_sha256(path)}},
        }))

    def dialogue(prompt, reply):
        return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]}

    smol = [dialogue(f"SmolTalk prompt {index}", f"SmolTalk response {index}") for index in range(24)]
    duplicate = int(np.random.default_rng(42).permutation(len(smol))[0])
    cache("HuggingFaceTB/smol-smoltalk", "default", "train", smol)
    cache("HuggingFaceTB/smol-smoltalk", "default", "test", [smol[duplicate]])
    for split in ("auxiliary_train", "validation", "test"):
        cache("cais/mmlu", "all", split, [{"question": f"MMLU {split} question", "choices": list("pqrs"),
                                         "answer": 0, "subject": "abstract_algebra"}])
    cache("openai/gsm8k", "main", "train", [{"question": f"GSM train problem {i}", "answer": f"Work\n#### {i}"}
                                         for i in range(24)])
    cache("openai/gsm8k", "main", "test", [{"question": "GSM test problem", "answer": "Work\n#### 2"}])
    tokenizer = make_tokenizer(merges=False)
    config = GPTConfig(sequence_len=256, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                       n_head=1, n_kv_head=1, n_embd=64, ffn_hidden_dim=128,
                       window_pattern="L", embedding_precision="C", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    save_checkpoint(tmp_path / "base_checkpoints" / "mixed", 0, model.state_dict(), None,
                    {"model_config": asdict(config)}, tokenizer=tokenizer)
    result = _run([
        "--device-type=cpu", "--attention-backend=sdpa", "--model-tag=mixed", "--model-step=0",
        "--device-batch-size=1", "--num-iterations=1", "--eval-every=-1", "--eval-tokens=4096",
        "--chatcore-every=-1", "--load-optimizer=0", "--mmlu-epochs=2", "--gsm8k-epochs=2",
        "--min-val-examples=1", "--min-val-targets=1", "--min-val-task-examples=1",
    ], tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    directory = tmp_path / "chatsft_checkpoints" / "mixed"
    meta = json.loads((directory / "meta_000001.json").read_bytes())
    train = meta["sft_data_audit"]["train"]
    assert train["counts"]["duplicates"] == 1
    # The 5% tail holdout rounds up to two rows from each 24-row source.
    assert train["task_examples"] == {"SmolTalk": 21, "MMLU": 2, "GSM8K": 44}
    report = json.loads((directory / "sft_eval_000001.json").read_bytes())
    assert report["validation"]["task_counts"] == {"SmolTalk": 2, "MMLU": 1, "GSM8K": 2}
    assert report["test"] is None
