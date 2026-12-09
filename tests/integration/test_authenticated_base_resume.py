"""Authenticated, offline BASE resume through the real entrypoint."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tiktoken
import torch

from data.base.prepare_pretrain_data import main as prepare_data
from nanochat.fingerprints import canonical_report_fingerprint
from nanochat.runtime.checkpoint_manager import load_checkpoint
from nanochat.tokenizer.tokenizer import (
    SPLIT_PATTERN,
    TOKENIZER_ADDED_TOKENS,
    RustBPETokenizer,
)
from scripts.tokenizer.tok_train import build_token_bytes, write_tokenizer_artifacts
from tasks.base.pretrain_data_audit import main as audit_data
from tasks.p0_contract import load_verified_data_audit_snapshot

ROOT = Path(__file__).resolve().parents[2]


def _build_fixture(root):
    train = root / "train.txt"
    valid = root / "valid.txt"
    benchmark = root / "benchmark.txt"
    train.write_text(
        "Botanists study the leaves of maple trees during the autumn season.\n"
        "A steam locomotive carries passengers through a valley before dawn.\n"
        "Astronomers document the orbit of a bright moon above a distant planet.\n",
        encoding="utf-8",
    )
    valid.write_text(
        "Ceramic bowls dry slowly on a wooden shelf beside an open window.\n"
        "Children practice a melody on their violins before the school concert.\n",
        encoding="utf-8",
    )
    benchmark.write_text(
        "Question: Which instrument measures atmospheric pressure?\n", encoding="utf-8"
    )
    data = root / "corpus"
    audit = root / "audit.json"
    prepare_data(
        [
            "--clean-text",
            "--train-input",
            str(train),
            "--val-input",
            str(valid),
            "--output-dir",
            str(data),
            "--txt-mode",
            "line",
        ]
    )
    ranks = {bytes([i]): i for i in range(256)}
    ranks[b"th"] = 256
    tokenizer = RustBPETokenizer(
        tiktoken.Encoding(
            name="gate_fixture",
            pat_str=SPLIT_PATTERN,
            mergeable_ranks=ranks,
            special_tokens={token: 257 + i for i, token in enumerate(TOKENIZER_ADDED_TOKENS)},
        )
    )
    tokenizer_dir = root / "tokenizer"
    write_tokenizer_artifacts(tokenizer, build_token_bytes(tokenizer), tokenizer_dir, {})
    assert (
        audit_data(
            [
                "--data-dir",
                str(data),
                "--tokenizer-dir",
                str(tokenizer_dir),
                "--benchmark-file",
                str(benchmark),
                "--audit-mode",
                "full",
                "--max-similarity-docs-per-split",
                "0",
                "--p0",
                "--output",
                str(audit),
            ]
        )
        == 0
    )
    assert json.loads(audit.read_text(encoding="utf-8"))["p0_eligible"]
    return data, audit


def test_mid_admits_only_the_corpus_bound_to_its_p0_report(tmp_path):
    from scripts.mid.mid_train import verify_mid_data

    corpus, audit = _build_fixture(tmp_path)
    fingerprint, freeze, evidence = verify_mid_data(str(corpus), str(audit))
    assert fingerprint == json.loads(audit.read_bytes())["data_fingerprint"]
    assert freeze["split_paths"]["train"]
    assert freeze["split_paths"]["val"]
    assert evidence["tokenizer_fingerprint"]
    _run_base(tmp_path, corpus, audit, "gqa-source", gqa_group_size=2)
    _, _, base_meta = load_checkpoint(tmp_path / "base_checkpoints" / "gqa-source", 3, "cpu")
    geometry = base_meta["user_config"]["attention_geometry"]
    assert geometry["n_head"] == 2 * geometry["n_kv_head"]
    assert geometry["kv_cache_bytes_per_token"] == 2 * geometry["n_kv_head"] * geometry["head_dim"] * 4

    _run_stage(tmp_path, ["-m", "scripts.mid.mid_train"], [
        "--model-tag", "gqa-source", "--model-step", "3",
        "--device-type", "cpu", "--no-compile", "--num-iterations", "1",
        "--eval-every", "-1", "--data-dir", str(corpus), "--data-audit-report", str(audit),
    ])
    _, _, mid_meta = load_checkpoint(tmp_path / "mid_checkpoints" / "gqa-source", 1, "cpu")
    assert mid_meta["data_fingerprint"] == fingerprint
    assert mid_meta["data_audit"] == evidence
    assert mid_meta["model_config"]["n_kv_head"] == geometry["n_kv_head"]

    with pytest.raises(ValueError, match="different MID corpus"):
        verify_mid_data(str(tmp_path / "other"), str(audit))

    shard = Path(freeze["split_paths"]["train"][0])
    with shard.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises((ValueError, RuntimeError)):
        verify_mid_data(str(corpus), str(audit))


def test_mid_update_uses_all_supervised_tokens_across_microbatches(tmp_path):
    corpus, audit = _build_fixture(tmp_path)
    _run_base(tmp_path, corpus, audit, "mid-parent", sequence_len=100)
    worker = """
import os
import torch
from scripts.mid import mid_train

original_loader = mid_train.tokenizing_distributed_data_loader_with_state_bos_bestfit
clip = mid_train.clip_grad_norm_and_check_

def record_gradients(parameters, max_norm):
    parameters = list(parameters)
    torch.save(
        [parameter.grad for parameter in parameters if parameter.grad is not None],
        os.environ["MID_TEST_GRADIENTS"],
    )
    return clip(parameters, max_norm)

def controlled_batches(tokenizer, batch_size, sequence_len, **kwargs):
    inputs = torch.arange(4 * sequence_len).view(4, sequence_len) % 256
    targets = torch.zeros_like(inputs)
    targets[1, :10] = 1
    targets[1, 10:] = -1
    targets[2:].fill_(-1)
    if os.environ["MID_TEST_EMPTY_WINDOW"] == "1":
        targets.fill_(-1)
    loader = original_loader(tokenizer, batch_size, sequence_len, **kwargs)
    for index, (_, _, state) in enumerate(loader):
        start = index * batch_size % len(inputs)
        stop = start + batch_size
        yield inputs[start:stop], targets[start:stop], state

mid_train.tokenizing_distributed_data_loader_with_state_bos_bestfit = controlled_batches
mid_train.clip_grad_norm_and_check_ = record_gradients
mid_train.main()
"""
    common = [
        "--model-tag", "mid-parent", "--model-step", "3", "--load-optimizer", "0",
        "--device-type", "cpu", "--no-compile", "--no-async-dataloader",
        "--optimizer-impl", "adamw", "--adamw-lr", "0.001", "--num-iterations", "1",
        "--total-batch-size", "400", "--grad-clip-norm", "1", "--eval-every", "-1",
        "--data-dir", str(corpus), "--data-audit-report", str(audit),
        "--profile-every", "1",
    ]

    def run_update(tag, batch_size, *, empty=False):
        profile = tmp_path / f"{tag}.jsonl"
        gradient_path = tmp_path / f"{tag}.pt"
        _run_stage(
            tmp_path, ["-c", worker], [
                *common, "--output-model-tag", tag, "--device-batch-size", str(batch_size),
                "--profile-jsonl", str(profile),
            ],
            expected_error="contains no supervised tokens" if empty else None,
            MID_TEST_EMPTY_WINDOW=str(int(empty)),
            MID_TEST_GRADIENTS=str(gradient_path),
        )
        directory = tmp_path / "mid_checkpoints" / tag
        if empty:
            assert not list(directory.glob("meta_*.json"))
            assert not gradient_path.exists()
            return
        events = [json.loads(line) for line in profile.read_text(encoding="utf-8").splitlines()]
        (update,) = [event for event in events if event["event"] == "train_step"]
        assert update["supervised_tokens"] == 110
        weights, optimizer, _ = load_checkpoint(directory, 1, "cpu", load_optimizer=True)
        return update["raw_loss"], weights, optimizer["state"], torch.load(
            gradient_path, weights_only=True,
        )

    full_loss, full_weights, full_optimizer, full_gradients = run_update("mid-full-batch", 4)
    full_norm = torch.linalg.vector_norm(torch.stack([grad.norm() for grad in full_gradients]))
    for batch_size in (2, 1):
        loss, weights, optimizer, gradients = run_update(f"mid-accumulated-{batch_size}", batch_size)
        norm = torch.linalg.vector_norm(torch.stack([grad.norm() for grad in gradients]))
        assert loss == pytest.approx(full_loss, abs=1e-6)
        torch.testing.assert_close(gradients, full_gradients, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(norm, full_norm, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(weights, full_weights, atol=1e-5, rtol=1e-6)
        torch.testing.assert_close(optimizer, full_optimizer, atol=1e-7, rtol=1e-6)
    run_update("mid-empty-window", 1, empty=True)


@pytest.mark.parametrize("decay_args", [(), ("--adamw-matrix-weight-decay", "0.2")],
                         ids=["default-decay", "grouped-decay"])
def test_mid_entrypoint_replays_a_two_update_checkpoint(tmp_path, decay_args):
    corpus, audit = _build_fixture(tmp_path)
    _run_base(tmp_path, corpus, audit, "mid-replay-parent")
    mixture = tmp_path / "mid-mixture.json"
    mixture.write_text(json.dumps({
        "schema": "nanochat.base_data_mix.v1",
        "components": [{"name": "fixture", "weight": 1, "train_shards": ["shard_00000.parquet"]}],
    }), encoding="utf-8")
    common = [
        "--device-type", "cpu", "--no-compile", "--no-async-dataloader",
        "--optimizer-impl", "adamw", "--adamw-lr", "0.001", "--num-iterations", "4",
        "--device-batch-size", "1", "--total-batch-size", "16", "--eval-every", "-1",
        "--eval-tokens", "16", "--save-every", "2", "--profile-every", "1",
        "--profile-batch-fingerprint", "--data-dir", str(corpus), "--data-audit-report", str(audit),
        "--data-mix-config", str(mixture),
    ]
    interrupt = """
import os
from scripts.mid import mid_train

save_checkpoint = mid_train.save_checkpoint

def interrupt_after_save(directory, step, *args, **kwargs):
    result = save_checkpoint(directory, step, *args, **kwargs)
    if step == 2:
        os._exit(0)
    return result

mid_train.save_checkpoint = interrupt_after_save
mid_train.main()
"""
    command = ["-m", "scripts.mid.mid_train"]
    common_source = [
        "--source", "base", "--model-tag", "mid-replay-parent",
        "--model-step", "3", "--load-optimizer", "0",
    ]
    full = tmp_path / "mid-full.jsonl"
    prefix = tmp_path / "mid-before-restart.jsonl"
    suffix = tmp_path / "mid-after-restart.jsonl"
    _run_stage(tmp_path, command, [
        *common, *decay_args, *common_source, "--output-model-tag", "mid-replay-full",
        "--profile-jsonl", str(full),
    ])
    _run_stage(tmp_path, ["-c", interrupt], [
        *common, *decay_args, *common_source, "--output-model-tag", "mid-replay-split",
        "--profile-jsonl", str(prefix),
    ])
    resume_args = [
        *common, "--source", "mid", "--model-tag", "mid-replay-split",
        "--model-step", "2", "--load-optimizer", "1", "--resume",
        "--profile-jsonl", str(suffix),
    ]
    missing_objective = """
from scripts.mid import mid_train

original_load = mid_train.load_model

def load_legacy_mid(*args, **kwargs):
    model, tokenizer, metadata = original_load(*args, **kwargs)
    metadata.pop("training_loss_reduction", None)
    return model, tokenizer, metadata

mid_train.load_model = load_legacy_mid
mid_train.main()
"""
    _run_stage(tmp_path, ["-c", missing_objective], resume_args,
               expected_error="MID resume training_loss_reduction")
    if decay_args:
        _run_stage(tmp_path, command, [*resume_args, decay_args[0], "0.3"],
                   expected_error="checkpoint uses 0.2")
    assert not suffix.exists()
    _run_stage(tmp_path, command, resume_args)

    def updates(path):
        events = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
        return [
            (event["step"], event["batch_fingerprint"], event["raw_loss"],
             event["lrm"], event["supervised_tokens"])
            for event in events if event["event"] == "train_step"
        ]

    expected_updates = updates(full)
    assert len(expected_updates) == 4
    assert all(fingerprint for _, fingerprint, _, _, _ in expected_updates)
    assert updates(prefix) + updates(suffix) == expected_updates
    checkpoint_root = tmp_path / "mid_checkpoints"
    expected_weights, expected_optimizer, expected_meta = load_checkpoint(
        checkpoint_root / "mid-replay-full", 4, "cpu", load_optimizer=True,
    )
    actual_weights, actual_optimizer, actual_meta = load_checkpoint(
        checkpoint_root / "mid-replay-split", 4, "cpu", load_optimizer=True,
    )
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert actual_optimizer["param_groups"] == expected_optimizer["param_groups"]
    torch.testing.assert_close(actual_optimizer["state"], expected_optimizer["state"], atol=0, rtol=0)
    assert actual_meta["dataloader_state_by_rank"] == expected_meta["dataloader_state_by_rank"]
    assert actual_meta["training_random_state"] == expected_meta["training_random_state"]
    assert actual_meta["data_mix_target_tokens"] == expected_meta["data_mix_target_tokens"]
    expected_supervised = sum(update[-1] for update in expected_updates)
    assert 0 < expected_supervised < 64  # Carry-over targets are masked by the real loader.
    assert actual_meta["data_mix_target_tokens"]["counts"] == {"fixture": expected_supervised}


def test_formal_base_gate_requires_current_unicode_policy(tmp_path):
    _, audit = _build_fixture(tmp_path)
    report, _ = load_verified_data_audit_snapshot(audit, require_p0=True)
    stale = dict(report, audit_policy=dict(report["audit_policy"], unicode_format_control_policy="old"))
    stale["report_fingerprint"] = canonical_report_fingerprint(stale)
    stale_path = tmp_path / "stale.json"
    stale_path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match=r"audit_policy\.unicode_format_control_policy"):
        load_verified_data_audit_snapshot(stale_path, require_p0=True)


def _run_base(
    root, data, audit, name, *, restart=False, interrupt=False, sequence_len=8,
    gqa_group_size=None, extra_args=(), expected_error=None, max_train_tokens=None,
):
    args = [
        "--model-tag",
        name,
        "--device-type",
        "cpu",
        "--hardware-preset",
        "off",
        "--no-compile",
        "--no-tie-embedding",
        "--no-eval-at-start",
        "--no-async-dataloader",
        "--memory-preflight-gib",
        "0",
        "--depth",
        "1",
        "--aspect-ratio",
        "16",
        "--head-dim",
        "8",
        "--device-batch-size",
        "1",
        "--total-batch-size",
        str(sequence_len),
        "--max-seq-len",
        str(sequence_len),
        "--eval-tokens",
        str(sequence_len),
        "--eval-every",
        "-1",
        "--optimizer-impl",
        "adamw",
        "--adamw-lr",
        "0.001",
        "--sample-every",
        "-1",
        "--core-metric-every",
        "-1",
        "--no-final-core-metric",
        "--no-final-sample",
        "--save-every",
        "1",
        "--data-dir",
        str(data),
        "--data-audit-report",
        str(audit),
    ]
    if gqa_group_size is not None:
        args.extend(["--gqa-group-size", str(gqa_group_size)])
    if restart:
        args.extend(["--resume-from-step", "1"])
    elif max_train_tokens is not None:
        args.extend(["--max-train-tokens", str(max_train_tokens)])
    else:
        args.extend(["--num-iterations", "3"])
    if interrupt:
        command = [
            sys.executable,
            "-c",
            "import os; from contextlib import ExitStack; from scripts.base import base_train as b\n"
            "save=b.save_checkpoint\n"
            "def stop_after_commit(directory, step, *args, **kwargs):\n"
            "    result=save(directory, step, *args, **kwargs)\n"
            "    if step == 1: os._exit(0)\n"
            "    return result\n"
            "b.save_checkpoint=stop_after_commit\n"
            "with ExitStack() as resources: b.main(resources)\n",
        ]
    else:
        command = [sys.executable, "-m", "scripts.base.base_train"]
    result = subprocess.run(
        command + args + list(extra_args),
        cwd=ROOT,
        env={
            **os.environ,
            "NANOCHAT_BASE_DIR": str(root),
            "NANOCHAT_TOKENIZER_TYPE": "bpe",
            "NANOCHAT_DTYPE": "float32",
            "OMP_NUM_THREADS": "1",
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    if expected_error is None:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0 and expected_error in result.stderr, result.stdout + result.stderr
    return result


def test_base_global_chunked_loss_with_fused_qkv_resumes_bitwise(tmp_path):
    data, audit = _build_fixture(tmp_path)
    common = {
        "gqa_group_size": 2,
        "extra_args": ("--qkv-fusion", "--loss-impl", "chunked_global", "--loss-chunk-size", "3"),
    }
    _run_base(tmp_path, data, audit, "global-full", **common)
    _run_base(tmp_path, data, audit, "global-split", interrupt=True, **common)
    _run_base(tmp_path, data, audit, "global-split", restart=True, **common)
    root = tmp_path / "base_checkpoints"
    full, split = (load_checkpoint(root / tag, 3, "cpu", load_optimizer=True)
                   for tag in ("global-full", "global-split"))
    torch.testing.assert_close(full[0], split[0], atol=0, rtol=0)
    assert full[1]["param_groups"] == split[1]["param_groups"]
    torch.testing.assert_close(full[1]["state"], split[1]["state"], atol=0, rtol=0)
    assert split[2]["model_config"]["qkv_fusion"]
    assert split[2]["user_config"]["loss_impl"] == "chunked_global"
    assert split[2]["user_config"]["loss_chunk_size"] == 3


def test_base_gqa_checkpoint_round_trips_qkv_and_adamw_and_can_continue(tmp_path):
    from nanochat.runtime.checkpoint_manager import save_checkpoint
    from scripts.checkpoint.migrate_qkv import migrate

    data, audit = _build_fixture(tmp_path)
    _run_base(tmp_path, data, audit, "split", interrupt=True, gqa_group_size=2)
    root = tmp_path / "base_checkpoints"
    source, fused, restored = [root / name for name in ("split", "fused", "restored")]
    original = {item.name: item.read_bytes() for item in source.iterdir() if item.is_file()}
    migrate(source, fused, 1, fused=True, with_adamw_state=True)
    migrate(fused, restored, 1, fused=False, with_adamw_state=True)
    expected_model, expected_optim, expected_meta = load_checkpoint(source, 1, "cpu", load_optimizer=True)
    actual_model, actual_optim, actual_meta = load_checkpoint(restored, 1, "cpu", load_optimizer=True)
    torch.testing.assert_close(actual_model, expected_model, rtol=0, atol=0)
    assert actual_optim["param_groups"] == expected_optim["param_groups"]
    torch.testing.assert_close(actual_optim["state"], expected_optim["state"], rtol=0, atol=0)
    for key in ("training_contract", "adamw_parameter_names", "loop_state", "training_random_state"):
        assert actual_meta[key] == expected_meta[key]
    assert actual_meta["conversion_method"] == "qkv_adamw_layout_transition"
    assert actual_meta["parent_checkpoint"]["model_tag"] == "fused"
    assert {item.name: item.read_bytes() for item in source.iterdir() if item.is_file()} == original
    with pytest.raises(ValueError, match="new directory"):
        migrate(source, fused, 1, fused=True)

    weights_only = root / "weights-only"
    migrate(source, weights_only, 1, fused=True)
    _, _, weights_meta = load_checkpoint(weights_only, 1, "cpu")
    assert weights_meta["conversion_method"] == "qkv_weights_only"
    assert "adamw_parameter_names" not in weights_meta
    assert not list(weights_only.glob("optim_*.pt"))

    legacy = root / "legacy"
    legacy_meta = {key: value for key, value in expected_meta.items() if key != "adamw_parameter_names"}
    save_checkpoint(legacy, 1, expected_model, expected_optim, legacy_meta)
    with pytest.raises(ValueError, match="parameter name manifest"):
        migrate(legacy, root / "legacy-state", 1, fused=True, with_adamw_state=True)
    migrate(legacy, root / "legacy-weights", 1, fused=True)

    _run_base(tmp_path, data, audit, "fused", restart=True, gqa_group_size=2)
    _, _, continued_meta = load_checkpoint(fused, 3, "cpu", load_optimizer=True)
    assert continued_meta["model_config"]["qkv_fusion"]
    assert continued_meta["model_config"]["n_head"] == 2 * continued_meta["model_config"]["n_kv_head"]
    assert continued_meta["loop_state"]["applied_update_count"] == 3


@pytest.mark.parametrize("cap", [None, 159], ids=["explicit-steps", "hard-token-cap"])
def test_base_entrypoint_resumes_an_authenticated_corpus_without_changing_schedule(tmp_path, cap):
    data, audit = _build_fixture(tmp_path)
    schedule = () if cap is None else ("--batch-size-schedule", "0:32,1:64")
    _run_base(tmp_path, data, audit, "continuous", max_train_tokens=cap, extra_args=schedule)
    _run_base(
        tmp_path, data, audit, "interrupted", interrupt=True,
        max_train_tokens=cap, extra_args=schedule,
    )
    split = tmp_path / "base_checkpoints" / "interrupted"
    assert (split / "meta_000001.json").is_file()
    assert not (split / "meta_000002.json").exists()
    _run_base(tmp_path, data, audit, "interrupted", restart=True, extra_args=("--attention-backend", "sdpa"))
    continuous = tmp_path / "base_checkpoints" / "continuous"
    final_step = 3 if cap is None else 2
    expected, expected_optim, expected_meta = load_checkpoint(
        continuous, final_step, "cpu", load_optimizer=True
    )
    actual, actual_optim, actual_meta = load_checkpoint(split, final_step, "cpu", load_optimizer=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual_optim["param_groups"] == expected_optim["param_groups"]
    torch.testing.assert_close(actual_optim["state"], expected_optim["state"], rtol=0, atol=0)
    for key in ("dataloader_state_by_rank", "training_data_stream", "training_contract", "training_random_state"):
        assert key in actual_meta
        assert actual_meta[key] == expected_meta[key]
    if cap is not None:
        assert actual_meta["training_horizon_source"] == "max_train_tokens"
        assert actual_meta["target_training_tokens"] == cap
        assert actual_meta["loop_state"]["total_training_tokens_seen"] == 96
        assert not (split / "meta_000003.json").exists()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp16_base_mid_sft_checkpoint_replays_rng_and_scaler(tmp_path):
    data, audit = _build_fixture(tmp_path)
    train = tmp_path / "sft-train.jsonl"
    val = tmp_path / "sft-val.jsonl"
    _write_jsonl(train, [
        {"prompt": "Name a fruit.", "completion": "Pear."},
        {"prompt": "Name a flower.", "completion": "Rose."},
    ])
    _write_jsonl(val, [{"prompt": "Name a metal.", "completion": "Iron."}])
    instrumented_entrypoint = """
import importlib
import os
import random
import sys
from contextlib import ExitStack

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.model.gpt import GPT

module = importlib.import_module(sys.argv.pop(1))
mode = sys.argv.pop(1)
original_forward = GPT.forward
original_save = module.save_checkpoint

class TestScaler(torch.amp.GradScaler):
    def __init__(self):
        # Make a missing restore change the scaler trajectory.
        super().__init__(init_scale=512 if mode == "resume" else 128, growth_interval=2)

torch.amp.GradScaler = TestScaler

def stochastic_loss(self, *args, **kwargs):
    result = original_forward(self, *args, **kwargs)
    noise = random.random() + np.random.random() + torch.rand(()).item()
    noise = noise + torch.rand((), device=args[0].device)
    if self.training and isinstance(result, torch.Tensor) and result.ndim == 0:
        return result * (1 + 0.01 * noise)
    return result

def stop_after_commit(directory, step, *args, **kwargs):
    result = original_save(directory, step, *args, **kwargs)
    if step == 2:
        os._exit(0)
    return result

GPT.forward = stochastic_loss
if mode == "interrupt":
    module.save_checkpoint = stop_after_commit
with sdpa_kernel(SDPBackend.MATH), ExitStack() as resources:
    if module.__name__ == "scripts.mid.mid_train":
        module.main()
    else:
        module.main(resources)
"""
    common = [
        "--device-type", "cuda", "--attention-backend", "sdpa", "--hardware-preset", "off",
        "--no-compile", "--max-seq-len", "64", "--device-batch-size", "1", "--total-batch-size", "64",
        "--save-every", "2", "--eval-every", "1", "--eval-tokens", "64",
        "--memory-preflight-gib", "0", "--optimizer-impl", "adamw", "--adamw-lr", "0.001",
    ]
    authenticated = ["--data-dir", str(data), "--data-audit-report", str(audit)]
    base_common = [
        *authenticated, "--depth", "1", "--aspect-ratio", "64", "--head-dim", "64",
        "--no-tie-embedding", "--core-metric-every", "-1", "--sample-every", "-1",
    ]
    stages = [
        ("scripts.base.base_train", "base_checkpoints", base_common,
         ["--model-tag", "base-full"], ["--model-tag", "base-split"],
         ["--model-tag", "base-split", "--resume-from-step", "2"]),
        ("scripts.mid.mid_train", "mid_checkpoints", authenticated,
         ["--source", "base", "--model-tag", "base-full", "--load-optimizer", "0", "--output-model-tag", "mid-full"],
         ["--source", "base", "--model-tag", "base-full", "--load-optimizer", "0", "--output-model-tag", "mid-split"],
         ["--source", "mid", "--model-tag", "mid-split", "--model-step", "2", "--load-optimizer", "1", "--resume"]),
        ("scripts.sft.chat_sft", "chatsft_checkpoints",
         ["--local-sft-train", str(train), "--local-sft-val", str(val), "--chatcore-every", "-1"],
         ["--model-source", "base", "--model-tag", "base-full", "--load-optimizer", "0", "--output-model-tag", "sft-full"],
         ["--model-source", "base", "--model-tag", "base-full", "--load-optimizer", "0", "--output-model-tag", "sft-split"],
         ["--model-source", "sft", "--model-tag", "sft-split", "--model-step", "2", "--load-optimizer", "1", "--resume"]),
    ]
    for module, directory, stage_flags, full, split, resume in stages:
        for mode, flags in (("full", full), ("interrupt", split), ("resume", resume)):
            horizon = [] if directory == "base_checkpoints" and mode == "resume" else ["--num-iterations", "3"]
            _run_stage(
                tmp_path, ["-c", instrumented_entrypoint, module, mode], [*common, *stage_flags, *flags, *horizon],
                NANOCHAT_DTYPE="float16", CUBLAS_WORKSPACE_CONFIG=":4096:8",
            )
        prefix = {"base_checkpoints": "base", "mid_checkpoints": "mid", "chatsft_checkpoints": "sft"}[directory]
        complete = tmp_path / directory / f"{prefix}-full"
        resumed = tmp_path / directory / f"{prefix}-split"
        expected_model, expected_optim, expected_meta = load_checkpoint(complete, 3, "cpu", load_optimizer=True)
        actual_model, actual_optim, actual_meta = load_checkpoint(resumed, 3, "cpu", load_optimizer=True)
        torch.testing.assert_close(actual_model, expected_model, rtol=0, atol=0)
        assert actual_optim["param_groups"] == expected_optim["param_groups"]
        torch.testing.assert_close(actual_optim["state"], expected_optim["state"], rtol=0, atol=0)
        state = actual_meta["training_random_state"]
        assert state == expected_meta["training_random_state"]
        assert state["ranks"][0]["grad_scaler"]["scale"] == 256
        assert state["ranks"][0]["grad_scaler"]["_growth_tracker"] == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", ["consumer", "chunked", "qkv", "fp16-overflow"])
def test_base_cuda_update_trajectory_after_restart(tmp_path, case):
    if case != "fp16-overflow" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires native BF16")
    data, audit = _build_fixture(tmp_path)
    entrypoint = """
import os
import sys
from contextlib import ExitStack

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from nanochat.data_loaders.dataloader import AsyncPrefetchIterator
from scripts.base import base_train

mode, case = sys.argv.pop(1), sys.argv.pop(1)
original_save = base_train.save_checkpoint

if case == "consumer":
    next_batch = AsyncPrefetchIterator.__next__
    synchronize = base_train.synchronize_training_step
    delivered = fences = 0

    def count_delivery(self):
        global delivered
        result = next_batch(self)
        if self.cuda_prefetch_device is not None:
            delivered += 1
        return result

    def check_end_fence(device, *, scope):
        global fences
        fences += 1
        if fences % 2 == 0:
            # The dedicated iterator enqueues one wait_event per delivered batch.
            # An early dequeue would leave the next update's event on this stream.
            assert delivered == fences
        return synchronize(device, scope=scope)

    AsyncPrefetchIterator.__next__ = count_delivery
    base_train.synchronize_training_step = check_end_fence

class InjectedOverflowScaler(torch.amp.GradScaler):
    def __init__(self):
        super().__init__(init_scale=512 if mode == "resume" else 128, growth_interval=100)
        self.attempts = 3 if mode == "resume" else 0

    def unscale_(self, optimizer):
        self.attempts += 1
        if self.attempts in {2, 4}:
            gradient = next(p.grad for g in optimizer.param_groups for p in g["params"] if p.grad is not None)
            with torch.no_grad():
                gradient.fill_(float("inf"))
        return super().unscale_(optimizer)

def stop_after_commit(directory, step, *args, **kwargs):
    result = original_save(directory, step, *args, **kwargs)
    if step == 2:
        os._exit(0)
    return result

if case == "fp16-overflow":
    torch.amp.GradScaler = InjectedOverflowScaler
if mode == "interrupt":
    base_train.save_checkpoint = stop_after_commit
with sdpa_kernel(SDPBackend.MATH), ExitStack() as resources:
    base_train.main(resources)
"""
    common = [
        "--device-type", "cuda", "--attention-backend", "sdpa", "--hardware-preset", "off",
        "--no-compile", "--max-seq-len", "64", "--device-batch-size", "1", "--total-batch-size", "128",
        "--save-every", "2", "--eval-every", "1", "--eval-tokens", "64",
        "--memory-preflight-gib", "0", "--optimizer-impl", "adamw", "--adamw-lr", "0.001",
        "--data-dir", str(data), "--data-audit-report", str(audit),
        "--depth", "1", "--aspect-ratio", "64", "--head-dim", "32", "--gqa-group-size", "2",
        "--no-tie-embedding", "--core-metric-every", "-1", "--sample-every", "-1",
        "--no-final-core-metric", "--no-final-sample", "--profile-every", "1",
        "--profile-batch-fingerprint", "--dataloader-cuda-stream", "--async-dataloader",
    ]
    case_flags = {
        "consumer": [],
        "chunked": ["--loss-impl", "chunked", "--loss-chunk-size", "7"],
        "qkv": ["--qkv-fusion"],
        "fp16-overflow": ["--fp16-overflow-action", "skip"],
    }
    profiles = {}
    for mode in ("full", "interrupt", "resume"):
        profile = tmp_path / f"{mode}.jsonl"
        profiles[mode] = profile
        timing = "consumer" if case == "consumer" and mode != "full" else "device"
        horizon = ["--resume-from-step", "2"] if mode == "resume" else ["--num-iterations", "4"]
        _run_stage(
            tmp_path, ["-c", entrypoint, mode, case],
            [*common, *case_flags[case], *horizon, "--training-timing-sync", timing,
             "--model-tag", "full" if mode == "full" else "split", "--profile-jsonl", str(profile)],
            NANOCHAT_DTYPE="float16" if case == "fp16-overflow" else "bfloat16",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )

    def trajectory(path):
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        fields = (
            "step", "batch_fingerprint", "raw_loss", "val_bpb", "optimizer_group_lrs",
            "lr_schedule_position", "grad_scale",
        )
        return [tuple(event.get(key) for key in fields) for event in events if event.get("batch_fingerprint")]

    expected = trajectory(profiles["full"])
    assert len(expected) == (6 if case == "fp16-overflow" else 4)
    assert trajectory(profiles["interrupt"]) + trajectory(profiles["resume"]) == expected
    full_dir, split_dir = [tmp_path / "base_checkpoints" / tag for tag in ("full", "split")]
    expected_model, expected_optim, expected_meta = load_checkpoint(full_dir, 4, "cpu", load_optimizer=True)
    actual_model, actual_optim, actual_meta = load_checkpoint(split_dir, 4, "cpu", load_optimizer=True)
    torch.testing.assert_close(actual_model, expected_model, rtol=0, atol=0)
    assert actual_optim["param_groups"] == expected_optim["param_groups"]
    torch.testing.assert_close(actual_optim["state"], expected_optim["state"], rtol=0, atol=0)
    for key in ("training_random_state", "dataloader_state_by_rank", "training_contract"):
        assert actual_meta[key] == expected_meta[key]
    for key in ("total_training_tokens_seen", "attempted_update_count", "applied_update_count", "skipped_update_count"):
        assert actual_meta["loop_state"][key] == expected_meta["loop_state"][key]
    if case == "fp16-overflow":
        assert actual_meta["loop_state"]["fp16_overflow"] == {"updates": 2, "micro_batches": 4}
        assert actual_meta["loop_state"]["attempted_update_count"] == 6
        assert actual_meta["loop_state"]["applied_update_count"] == 4
        assert actual_meta["loop_state"]["skipped_update_count"] == 2
        assert actual_meta["training_random_state"]["ranks"][0]["grad_scaler"]["scale"] == 32


def test_base_does_not_advance_with_zero_global_supervision(tmp_path):
    data, audit = _build_fixture(tmp_path)
    _run_base(
        tmp_path, data, audit, "zero-supervision",
        extra_args=("--early-position-loss-weight", "0", "--early-position-loss-fraction", "1"),
        expected_error="requires positive, finite global supervision weight",
    )
    output = tmp_path / "base_checkpoints" / "zero-supervision"
    assert not list(output.glob("meta_*.json"))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_base_bf16_update_is_invariant_to_common_token_weight(tmp_path, monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    data, audit = _build_fixture(tmp_path)
    run = subprocess.run

    def run_bf16(command, **kwargs):
        kwargs["env"]["NANOCHAT_DTYPE"] = "bfloat16"
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_bf16)
    device_args = ("--attention-backend", "sdpa") if device == "cuda" else ()
    checkpoints = []
    for tag, weight in (("ordinary", "0.5"), ("tiny", "1.5e-38"), ("large", "1e308")):
        _run_base(
            tmp_path, data, audit, tag, sequence_len=512,
            extra_args=(
                "--device-type", device, *device_args, "--num-iterations", "1",
                "--total-batch-size", "1024", "--weight-decay", "0",
                "--early-position-loss-weight", weight, "--early-position-loss-fraction", "1",
            ),
        )
        model, optimizer, metadata = load_checkpoint(
            tmp_path / "base_checkpoints" / tag, 1, "cpu", load_optimizer=True,
        )
        assert metadata["loop_state"]["applied_update_count"] == 1
        assert any(torch.count_nonzero(group["exp_avg"]) for group in optimizer["state"].values())
        checkpoints.append((model, optimizer["state"]))

    for result in checkpoints[1:]:
        torch.testing.assert_close(result, checkpoints[0], rtol=0, atol=0)


def test_base_weighted_update_accounts_for_unequal_and_empty_microbatches(tmp_path, monkeypatch):
    data, audit = _build_fixture(tmp_path)
    entrypoint = """
import torch
from contextlib import ExitStack
from scripts.base import base_train as base

original_loader = base.tokenizing_distributed_data_loader_with_state_bos_bestfit

def controlled_batches(tokenizer, batch_size, sequence_len, **kwargs):
    inputs = torch.arange(3 * sequence_len).view(3, sequence_len) % 256
    targets = torch.full_like(inputs, -1)
    targets[1, :sequence_len // 2] = 3
    targets[2, :] = 7
    loader = original_loader(tokenizer, batch_size, sequence_len, **kwargs)
    for index, (x, y, state) in enumerate(loader):
        rows = (torch.arange(batch_size) + index * batch_size) % len(inputs)
        x.copy_(inputs[rows])
        y.copy_(targets[rows])
        yield x, y, state

base.tokenizing_distributed_data_loader_with_state_bos_bestfit = controlled_batches
with ExitStack() as resources:
    base.main(resources)
"""
    run = subprocess.run

    def run_controlled(command, **kwargs):
        if command[1:3] == ["-m", "scripts.base.base_train"]:
            command = [command[0], "-c", entrypoint, *command[3:]]
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_controlled)
    moments = []
    for batch_size in (1, 3):
        tag = f"weighted-batch-{batch_size}"
        _run_base(
            tmp_path, data, audit, tag, sequence_len=64,
            extra_args=(
                "--num-iterations", "1", "--total-batch-size", "192", "--weight-decay", "0",
                "--device-batch-size", str(batch_size),
                "--early-position-loss-weight", "0.05", "--early-position-loss-fraction", "0.5",
            ),
        )
        _, optimizer, _ = load_checkpoint(tmp_path / "base_checkpoints" / tag, 1, "cpu", load_optimizer=True)
        moments.append({key: group["exp_avg"] for key, group in optimizer["state"].items()})
    assert any(torch.count_nonzero(value) for value in moments[0].values())
    torch.testing.assert_close(moments[0], moments[1], rtol=2e-5, atol=5e-9)


@pytest.mark.parametrize("weight", [1.0, 0.01])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_base_loss_spike_stops_before_update_even_with_small_token_weights(tmp_path, monkeypatch, weight, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device_args = ("--device-type", device)
    if device == "cuda":
        device_args += ("--attention-backend", "sdpa")
    data, audit = _build_fixture(tmp_path)
    instrumented_entrypoint = """
from contextlib import ExitStack
from nanochat.model.gpt import GPT
from scripts.base import base_train

original_forward = GPT.forward
training_forwards = 0

def spike_on_second_forward(self, inputs, targets=None, **kwargs):
    global training_forwards
    loss = original_forward(self, inputs, targets, **kwargs)
    if self.training and targets is not None:
        training_forwards += 1
        if training_forwards == 2:
            return loss * 10
    return loss

GPT.forward = spike_on_second_forward
with ExitStack() as resources:
    base_train.main(resources)
"""
    run = subprocess.run

    def run_instrumented(command, **kwargs):
        if command[1:3] == ["-m", "scripts.base.base_train"]:
            command = [command[0], "-c", instrumented_entrypoint, *command[3:]]
        return run(command, **kwargs)

    profile = tmp_path / "loss-spike.jsonl"
    monkeypatch.setattr(subprocess, "run", run_instrumented)
    _run_base(
        tmp_path, data, audit, "loss-spike",
        extra_args=(
            *device_args,
            "--early-position-loss-weight", str(weight), "--early-position-loss-fraction", "1",
            "--loss-spike-ratio", "2", "--loss-spike-action", "stop", "--profile-jsonl", str(profile),
        ),
    )
    events = [json.loads(line) for line in profile.read_text(encoding="utf-8").splitlines()]
    skipped, = [event for event in events if event["event"] == "train_update_skipped"]
    assert skipped["reason"] == "loss_spike" and skipped["applied_update_count"] == 1
    assert events[-1]["final_step"] == 1
    assert not (tmp_path / "base_checkpoints" / "loss-spike" / "meta_000002.json").exists()


def test_base_early_stop_commits_the_last_update_and_does_not_advance(tmp_path):
    data, audit = _build_fixture(tmp_path)
    _run_base(
        tmp_path, data, audit, "early-stop",
        extra_args=("--eval-every", "1", "--early-stop-patience", "1", "--early-stop-min-delta", "100"),
    )
    output = tmp_path / "base_checkpoints" / "early-stop"
    metadata = json.loads((output / "meta_000002.json").read_text(encoding="utf-8"))
    assert metadata["early_stop"]["triggered"]
    assert metadata["early_stop"]["bad_evals"] == 1
    assert not (output / "meta_000003.json").exists()


def _run_stage(root, command, args, *, expected_error=None, **environment):
    result = subprocess.run(
        [sys.executable, *command, *args],
        cwd=ROOT,
        env={
            **os.environ,
            "NANOCHAT_BASE_DIR": str(root),
            "NANOCHAT_TOKENIZER_TYPE": "bpe",
            "NANOCHAT_DTYPE": "float32",
            "OMP_NUM_THREADS": "1",
            **environment,
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    if expected_error is None:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0 and expected_error in result.stderr, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("loss_impl", "decay_args"),
    [("valid_only", ()), ("chunked_valid_only_global", ()),
     ("valid_only", ("--adamw-matrix-weight-decay", "0.2"))],
    ids=["valid_only", "chunked_valid_only_global", "grouped-decay"],
)
def test_sft_checkpoint_before_first_validation_can_resume(tmp_path, loss_impl, decay_args):
    data, audit = _build_fixture(tmp_path)
    _run_base(tmp_path, data, audit, "sft-parent", sequence_len=64)
    train = tmp_path / "sft-resume-train.jsonl"
    val = tmp_path / "sft-resume-val.jsonl"
    _write_jsonl(train, [
        {"prompt": "Name a fruit.", "completion": "Pear."},
        {"prompt": "Name a flower.", "completion": "Rose."},
    ])
    _write_jsonl(val, [{"prompt": "Name a metal.", "completion": "Iron."}])
    common = [
        "--device-type", "cpu", "--hardware-preset", "off", "--no-compile",
        "--max-seq-len", "64", "--device-batch-size", "1", "--total-batch-size", "64",
        "--num-iterations", "-1", "--save-every", "1", "--eval-every", "-1",
        "--eval-tokens", "64", "--chatcore-every", "-1",
        "--loss-impl", loss_impl, "--loss-chunk-size", "5",
        "--local-sft-train", str(train), "--local-sft-val", str(val),
    ]
    interrupt = """
from contextlib import ExitStack
import os
from scripts.sft import chat_sft
save = chat_sft.save_checkpoint
def stop(directory, step, *args, **kwargs):
    result = save(directory, step, *args, **kwargs)
    if step == 1:
        os._exit(0)
    return result
chat_sft.save_checkpoint = stop
with ExitStack() as resources:
    chat_sft.main(resources)
"""
    _run_stage(tmp_path, ["-c", interrupt], [
        *common, *decay_args, "--model-source", "base", "--model-tag", "sft-parent", "--model-step", "3",
        "--output-model-tag", "sft-interrupted", "--load-optimizer", "0",
    ])
    directory = tmp_path / "chatsft_checkpoints" / "sft-interrupted"
    _, _, first = load_checkpoint(directory, 1, "cpu")
    assert first["val_bpb"] is None
    assert first["min_val_bpb"] is None
    assert first["loop_state"]["min_val_bpb"] is None
    assert first["best_step"] is None
    assert not (directory / "meta_000002.json").exists()

    profile_path = tmp_path / "sft-replayed-source-counts.jsonl"
    _run_stage(tmp_path, ["-m", "scripts.sft.chat_sft"], [
        *common, "--model-source", "sft", "--model-tag", "sft-interrupted",
        "--model-step", "1", "--load-optimizer", "1", "--resume",
        "--profile-jsonl", str(profile_path),
    ])
    _, optimizer, final = load_checkpoint(directory, 2, "cpu", load_optimizer=True)
    assert final["completed_updates"] == 2
    assert final["val_bpb"] is not None
    assert final["best_step"] == 2
    assert final["user_config"]["loss_impl"] == loss_impl
    if decay_args:
        assert final["user_config"]["adamw_matrix_weight_decay"] == .2
        matrix, = [group for group in optimizer["param_groups"] if group["decay_group"] == "matrix"]
        assert matrix["weight_decay"] == .2
    events = [json.loads(line) for line in profile_path.read_text(encoding="utf-8").splitlines()]
    (source,) = events[-1]["data_source_mix"]
    assert source["sampled_records"] == source["consumed_records"] == 2
    assert 0 < source["supervised_tokens"] < source["packed_tokens"]
    assert source["actual_ratio"] == 1

    diagnostic = tmp_path / "sft-diagnostic.jsonl"
    _write_jsonl(diagnostic, [
        {"messages": [
            {"role": "system", "content": "简答。"},
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "reasoning_content": "1+1=2", "content": "2"},
        ]},
    ])
    report_path = tmp_path / "sft-regions.json"
    _run_stage(tmp_path, ["-m", "scripts.evaluation.sft_region_loss"], [
        "--data", str(diagnostic), "--model-tag", "sft-interrupted", "--model-step", "2",
        "--output", str(report_path),
    ])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["examples"] == 1
    assert report["regions"]["reasoning"]["supervised_tokens"] == 5
    assert report["regions"]["answer"]["supervised_tokens"] == 1
    assert report["regions"]["assistant_ending"]["supervised_tokens"] == 1
    assert report["regions"]["system"]["mean_loss"] is None

    flat_validation = """
from contextlib import ExitStack
from scripts.sft import chat_sft

chat_sft.evaluate_bpb = lambda *args, **kwargs: 1.0
with ExitStack() as resources:
    chat_sft.main(resources)
"""
    _run_stage(tmp_path, ["-c", flat_validation], [
        *common, "--num-iterations", "1", "--eval-every", "1", "--early-stop-patience", "1",
        "--model-source", "base", "--model-tag", "sft-parent", "--model-step", "3",
        "--output-model-tag", "sft-budget", "--load-optimizer", "0",
    ])
    _, _, budget = load_checkpoint(tmp_path / "chatsft_checkpoints" / "sft-budget", 1, "cpu")
    assert budget["loop_state"]["early_stop_triggered"] is False
    assert budget["loop_state"]["stop_reason"] is None
    assert budget["val_bpb"] == 1.0


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def test_dpo_resumes_saved_adamw_decay_groups(tmp_path):
    data, audit = _build_fixture(tmp_path)
    _run_base(tmp_path, data, audit, "dpo-base", sequence_len=64)
    sft_train = tmp_path / "sft-train.jsonl"
    sft_val = tmp_path / "sft-val.jsonl"
    _write_jsonl(sft_train, [{"prompt": "Fruit?", "completion": "Pear."}])
    _write_jsonl(sft_val, [{"prompt": "Metal?", "completion": "Iron."}])
    cpu = ["--device-type", "cpu", "--hardware-preset", "off"]
    _run_stage(tmp_path, ["-m", "scripts.sft.chat_sft"], [
        *cpu, "--no-compile", "--model-source", "base", "--model-tag", "dpo-base",
        "--model-step", "3", "--output-model-tag", "dpo-sft", "--load-optimizer", "0",
        "--num-iterations", "1", "--max-seq-len", "64", "--device-batch-size", "1",
        "--total-batch-size", "64", "--eval-tokens", "64", "--chatcore-every", "-1",
        "--local-sft-train", str(sft_train), "--local-sft-val", str(sft_val),
    ])
    pairs = tmp_path / "pairs.jsonl"
    _write_jsonl(pairs, [{"prompt": "What is 1 + 1?", "chosen": "2", "rejected": "3"}])
    common = [
        *cpu, "--preference-train", str(pairs), "--num-iterations", "2",
        "--examples-per-step", "1", "--save-every", "1",
    ]
    fresh = [
        *common, "--model-source", "sft", "--model-tag", "dpo-sft", "--model-step", "1",
        "--adamw-matrix-weight-decay", "0.2",
    ]
    interrupt = """
import os
import runpy
from nanochat.runtime import checkpoint_manager
save = checkpoint_manager.save_checkpoint

def stop(directory, step, *args, **kwargs):
    result = save(directory, step, *args, **kwargs)
    if step == 1:
        os._exit(0)
    return result

checkpoint_manager.save_checkpoint = stop
runpy.run_module("scripts.preference.chat_dpo", run_name="__main__")
"""
    command = ["-m", "scripts.preference.chat_dpo"]
    _run_stage(tmp_path, command, [*fresh, "--output-model-tag", "dpo-full"])
    _run_stage(tmp_path, ["-c", interrupt], [*fresh, "--output-model-tag", "dpo-split"])
    _run_stage(tmp_path, command, [
        *common, "--model-source", "dpo", "--model-tag", "dpo-split", "--model-step", "1", "--resume",
    ])
    root = tmp_path / "chatdpo_checkpoints"
    expected_model, expected_opt, _ = load_checkpoint(root / "dpo-full", 2, "cpu", load_optimizer=True)
    model, opt, metadata = load_checkpoint(root / "dpo-split", 2, "cpu", load_optimizer=True)
    torch.testing.assert_close(model, expected_model, atol=0, rtol=0)
    assert opt["param_groups"] == expected_opt["param_groups"]
    torch.testing.assert_close(opt["state"], expected_opt["state"], atol=0, rtol=0)
    assert metadata["user_config"]["adamw_matrix_weight_decay"] == .2


def test_step_prm_updates_policy_when_final_rewards_tie(tmp_path):
    corpus, audit = _build_fixture(tmp_path)
    _run_base(tmp_path, corpus, audit, "process-base", sequence_len=512)
    train = tmp_path / "process-sft-train.jsonl"
    val = tmp_path / "process-sft-val.jsonl"
    for path, question in ((train, "Add one and one."), (val, "Add one and two.")):
        _write_jsonl(path, [{"messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "reasoning_content": "<step>Add.</step>", "content": "<answer>2</answer>"},
        ]}])
    _run_stage(tmp_path, ["-m", "scripts.sft.chat_sft"], [
        "--device-type", "cpu", "--hardware-preset", "off", "--no-compile",
        "--model-source", "base", "--model-tag", "process-base", "--model-step", "3",
        "--output-model-tag", "process-sft", "--load-optimizer", "0", "--optimizer-impl", "adamw",
        "--adamw-lr", "0.001", "--num-iterations", "1", "--max-seq-len", "512",
        "--total-batch-size", "512", "--device-batch-size", "1", "--eval-tokens", "512",
        "--chatcore-every", "-1", "--local-sft-train", str(train), "--local-sft-val", str(val),
    ])

    process_train = tmp_path / "prm-train.jsonl"
    process_val = tmp_path / "prm-val.jsonl"
    for path, prompt in ((process_train, "Divide 10 by 2."), (process_val, "Divide 12 by 3.")):
        _write_jsonl(path, [{"prompt": prompt, "steps": [
            {"text": "Set up division.", "label": 1}, {"text": "Divide by zero.", "label": 0},
        ]}])
    prm_path = tmp_path / "prm.pt"
    _run_stage(tmp_path, ["-m", "scripts.prm.chat_prm"], [
        "--device-type", "cpu", "--model-tag", "process-sft", "--model-step", "1",
        "--process-train", str(process_train), "--process-val", str(process_val),
        "--device-batch-size", "2", "--examples-per-step", "2", "--num-iterations", "1",
        "--output", str(prm_path),
    ])

    train_rl = tmp_path / "process-rl-train.jsonl"
    val_rl = tmp_path / "process-rl-val.jsonl"
    for path, prompt in ((train_rl, "What is 2+2?"), (val_rl, "What is 4+0?")):
        _write_jsonl(path, [{"id": path.stem, "domain": "math", "prompt": prompt,
                             "verifier": {"type": "math_answer", "expected": "4"}}])

    # Fix the sampled continuations so this test covers both group fallback and
    # a policy update driven solely by step credits. The verifier always ties.
    worker = r"""
from contextlib import ExitStack
import torch
from scripts.rl import chat_rl as rl

train_draws = 0
policy_objective = rl.token_level_policy_gradient_sum

@torch.no_grad()
def generate(
    self, tokens, *, num_samples, return_logprobs=False, include_terminal_tokens=False,
    return_terminal_token_ids=False, **kwargs,
):
    global train_draws
    if return_logprobs:
        train_draws += 1
    sequences, masks, sampled = [], [], []
    eos = self.tokenizer.get_eos_token_id()
    for index in range(num_samples):
        first = 'untagged' if train_draws == 1 and index == 0 else '<step>Check.</step>'
        generated = (
            self.tokenizer.encode_ordinary(first) + [self.tokenizer.encode_special('</think>')]
            + self.tokenizer.encode_ordinary('<answer>0</answer>')
        )
        if include_terminal_tokens:
            generated.append(eos)
        ids = tokens + generated
        sequences.append(ids)
        masks.append([0] * len(tokens) + [1] * len(generated))
        if return_logprobs:
            sequence = torch.tensor([ids])
            logp = -self.model(sequence[:, :-1], sequence[:, 1:], loss_reduction='none')
            sampled.append([0.0] + logp.flatten().tolist())
    result = (sequences, masks, sampled) if return_logprobs else (sequences, masks)
    if return_terminal_token_ids:
        result += ([eos] * num_samples,)
    return result

def check_credit(logp, advantages, mask):
    assert advantages.shape == logp.shape
    for row, valid in zip(advantages, mask, strict=True):
        generated_credit = row[valid]
        if train_draws == 1:
            assert not generated_credit.any()
        else:
            assert generated_credit[0] > 0
            assert generated_credit[-2:].eq(0).all()
    return policy_objective(logp, advantages, mask)

rl.Engine.generate_batch = generate
rl.token_level_policy_gradient_sum = check_credit
with ExitStack() as resources:
    rl.main(resources)
"""
    profile = tmp_path / "process-rl-profile.jsonl"
    _run_stage(tmp_path, ["-c", worker], [
        "--device-type", "cpu", "--hardware-preset", "off",
        "--model-tag", "process-sft", "--model-step", "1", "--output-model-tag", "process-rl",
        "--optimizer-impl", "adamw", "--adamw-lr", "0.001", "--task-train", str(train_rl),
        "--task-val", str(val_rl), "--examples-per-step", "1", "--num-samples", "2",
        "--device-batch-size", "2", "--max-new-tokens", "48", "--eval-examples", "1",
        "--eval-num-samples", "2", "--save-every", "1", "--profile-jsonl", str(profile),
        "--reasoning-mode", "--process-step-prompt", "--process-reward-model-checkpoint", str(prm_path),
        "--prm-credit-assignment", "step", "--prm-weight", "0.25", "--prm-reference-mean", "0",
    ])
    events = [json.loads(line) for line in profile.read_text(encoding="utf-8").splitlines()]
    groups = [event for event in events if event["event"] == "prm_rollout"]
    assert [event["applied"] for event in groups] == [False, True]
    assert groups[0]["failures"] == {"text_outside_steps": 1}
    assert groups[1]["scored"] == 2
    policy, _, meta = load_checkpoint(tmp_path / "chatrl_checkpoints" / "process-rl", 1, "cpu")
    parent, _, _ = load_checkpoint(tmp_path / "chatsft_checkpoints" / "process-sft", 1, "cpu")
    assert not torch.equal(policy["lm_head.weight"], parent["lm_head.weight"])
    assert meta["training_contract"]["configuration"]["prm_credit_assignment"] == "step"


_RL_WORKER = r"""
import hashlib
import json
import os
import random
from contextlib import ExitStack
from scripts.rl import chat_rl as rl

train = os.environ["A30_RL_TRAIN"]
with open(train, encoding="utf-8") as handle:
    indices = list(range(sum(1 for _ in handle)))
random.Random("nanochat-rl:42:0").shuffle(indices)
payload = f"42:train:0:{indices[0]}:0:2:2".encode()
skip_seed = int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little") & 0x7fffffff
active_seed = None
candidate = 0
generate = rl.Engine.generate_batch
verify = rl.MultiDomainTask.evaluate_detail
policy_sum = rl.token_level_policy_gradient_sum

def policy_sum_with_invalid_loss(*args, **kwargs):
    total, count = policy_sum(*args, **kwargs)
    return total + float("inf"), count

if os.environ["A30_RL_INVALID_LOSS"] == "1":
    rl.token_level_policy_gradient_sum = policy_sum_with_invalid_loss

def generate_and_record(self, tokens, *args, **kwargs):
    global active_seed, candidate
    result = generate(self, tokens, *args, **kwargs)
    if kwargs.get("include_terminal_tokens"):
        active_seed = kwargs["seed"]
        candidate = 0
        with open(os.environ["A30_RL_TRACE"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps([active_seed, *result]) + "\n")
    return result

def controlled_reward(self, conversation, completion):
    global candidate
    if self.path != train:
        return verify(self, conversation, completion)
    candidate += 1
    correct = active_seed != skip_seed and candidate % 2 == 0
    with open(os.environ["A30_RL_TRACE"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(["reward", correct]) + "\n")
    from types import SimpleNamespace
    return SimpleNamespace(correct=correct, process_score=0.0)

save = rl.save_checkpoint
def stop_after_commit(directory, step, *args, **kwargs):
    result = save(directory, step, *args, **kwargs)
    if step == 1 and os.environ.get("A30_RL_INTERRUPT") == "1":
        os._exit(0)
    return result

rl.Engine.generate_batch = generate_and_record
rl.MultiDomainTask.evaluate_detail = controlled_reward
rl.save_checkpoint = stop_after_commit
with ExitStack() as resources:
    rl.main(resources)
"""


@pytest.mark.slow
@pytest.mark.parametrize("decay_args", [(), ("--adamw-matrix-weight-decay", "0.2")],
                         ids=["default-decay", "grouped-decay"])
def test_cpu_base_sft_rl_pipeline_and_rl_replay_after_skipped_rollout(tmp_path, decay_args):
    data, audit = _build_fixture(tmp_path)
    _run_base(tmp_path, data, audit, "chain-base", sequence_len=64)
    train_sft = tmp_path / "sft-train.jsonl"
    val_sft = tmp_path / "sft-val.jsonl"
    for path, question, answer in [
        (train_sft, "Fruit?", "Apple."),
        (val_sft, "Color?", "Blue."),
    ]:
        _write_jsonl(
            path,
            [
                {
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                }
            ],
        )
    _run_stage(
        tmp_path,
        ["-m", "scripts.sft.chat_sft"],
        [
            "--device-type",
            "cpu",
            "--hardware-preset",
            "off",
            "--no-compile",
            "--model-source",
            "base",
            "--model-tag",
            "chain-base",
            "--model-step",
            "3",
            "--output-model-tag",
            "chain-sft",
            "--load-optimizer",
            "0",
            "--optimizer-impl",
            "adamw",
            "--adamw-lr",
            "0.001",
            "--num-iterations",
            "1",
            "--max-seq-len",
            "64",
            "--total-batch-size",
            "64",
            "--device-batch-size",
            "1",
            "--eval-tokens",
            "64",
            "--chatcore-every",
            "-1",
            "--local-sft-train",
            str(train_sft),
            "--local-sft-val",
            str(val_sft),
        ],
    )
    sft_dir = tmp_path / "chatsft_checkpoints" / "chain-sft"
    sft_weights, _, _ = load_checkpoint(sft_dir, 1, "cpu")
    base_weights, _, _ = load_checkpoint(tmp_path / "base_checkpoints" / "chain-base", 3, "cpu")
    assert not torch.equal(sft_weights["lm_head.weight"], base_weights["lm_head.weight"])

    sft_audit = tmp_path / "sft-audit.json"
    _run_stage(
        tmp_path, ["-m", "tasks.sft.sft_audit"],
        ["--train", str(train_sft), "--val", str(val_sft), "--output", str(sft_audit)],
    )
    final_test = tmp_path / "sft-test.jsonl"
    _write_jsonl(final_test, [{
        "messages": [
            {"role": "user", "content": "Pet"},
            {"role": "assistant", "content": "Dog"},
            {"role": "user", "content": "It?"},
            {"role": "assistant", "content": "Dog"},
        ],
    }])
    comparison = tmp_path / "sft-comparison.json"
    compare_args = [
        "--sft-model-tag", "chain-sft", "--sft-audit", str(sft_audit),
        "--max-new-tokens", "2",
    ]
    _run_stage(
        tmp_path, ["-m", "scripts.evaluation.sft_compare"],
        [*compare_args, "--test", "multi_turn", "exact", str(final_test), "--output", str(comparison)],
    )
    report = json.loads(comparison.read_text(encoding="utf-8"))
    assert report["base_checkpoint"]["step"] == 3
    assert report["sft_checkpoint"]["step"] == 1
    assert {row["history"] for row in report["summary"]} == {"reference", "generated"}
    assert {row["turn"] for row in report["summary"]} == {"first", "followup"}
    assert all(row["paired_generated"] == 1 for row in report["summary"])

    leaked_test = tmp_path / "leaked-test.jsonl"
    _write_jsonl(leaked_test, [{"prompt": "Color?", "completion": "Different answer."}])
    leaked_report = tmp_path / "leaked-comparison.json"
    with pytest.raises(AssertionError, match="final test overlaps SFT validation"):
        _run_stage(
            tmp_path, ["-m", "scripts.evaluation.sft_compare"],
            [*compare_args, "--test", "novel", "exact", str(leaked_test), "--output", str(leaked_report)],
        )
    assert not leaked_report.exists()

    train_rl = tmp_path / "rl-train.jsonl"
    val_rl = tmp_path / "rl-val.jsonl"
    _write_jsonl(
        train_rl,
        [
            {
                "id": "one",
                "domain": "math",
                "prompt": "2+2?",
                "verifier": {"type": "math_answer", "expected": "4"},
            },
            {
                "id": "two",
                "domain": "math",
                "prompt": "2+3?",
                "verifier": {"type": "math_answer", "expected": "5"},
            },
        ],
    )
    _write_jsonl(
        val_rl,
        [
            {
                "id": "three",
                "domain": "math",
                "prompt": "3+3?",
                "verifier": {"type": "math_answer", "expected": "6"},
            },
        ],
    )

    def run_rl(tag, *, resume=False, stop=False, invalid_loss=False):
        trace = tmp_path / f"{tag}.jsonl"
        profile = tmp_path / f"{tag}-profile.jsonl"
        args = [
            "--device-type",
            "cpu",
            "--hardware-preset",
            "off",
            "--model-source",
            "rl" if resume else "sft",
            "--model-tag",
            tag if resume else "chain-sft",
            "--model-step",
            "1",
            "--output-model-tag",
            tag,
            "--optimizer-impl",
            "adamw",
            "--adamw-lr",
            "0.001",
            "--task-train",
            str(train_rl),
            "--task-val",
            str(val_rl),
            "--num-epochs",
            "1",
            "--examples-per-step",
            "1",
            "--num-samples",
            "2",
            "--device-batch-size",
            "2",
            "--max-new-tokens",
            "3",
            "--eval-examples",
            "1",
            "--eval-num-samples",
            "2",
            "--eval-every",
            "10",
            "--save-every",
            "1",
            "--profile-jsonl",
            str(profile),
            "--kl-coef",
            "0.01",
            "--reference-model-source",
            "sft",
            "--reference-model-tag",
            "chain-sft",
            "--reference-model-step",
            "1",
        ]
        if resume:
            args.append("--resume")
        else:
            args.extend(decay_args)
        _run_stage(
            tmp_path,
            ["-c", _RL_WORKER],
            args,
            expected_error="non-finite RL loss/gradient" if invalid_loss else None,
            A30_RL_TRAIN=str(train_rl),
            A30_RL_TRACE=str(trace),
            A30_RL_INTERRUPT=str(int(stop)),
            A30_RL_INVALID_LOSS=str(int(invalid_loss)),
        )
        if invalid_loss:
            assert not list((tmp_path / "chatrl_checkpoints" / tag).glob("meta_*.json"))
            return
        records = [json.loads(line) for line in profile.read_text().splitlines()]
        audits = [record for record in records if record["event"] == "sampling_logprob_audit"]
        assert audits
        for audit in audits:
            assert audit["sampling_logprob_count"] > 0
            assert audit["sampling_logprob_nonfinite_count"] == 0
            assert audit["sampling_logprob_max_abs_diff"] < 1e-5
        return trace

    expected_trace = run_rl("rl-full")
    run_rl("rl-split", stop=True)
    split = tmp_path / "chatrl_checkpoints" / "rl-split"
    _, _, saved = load_checkpoint(split, 1, "cpu")
    assert saved["loop_state"]["rollout_batches_consumed"] == 2
    actual_trace = run_rl("rl-split", resume=True)
    assert actual_trace.read_bytes() == expected_trace.read_bytes()

    expected, expected_opt, expected_meta = load_checkpoint(
        tmp_path / "chatrl_checkpoints" / "rl-full", 2, "cpu", load_optimizer=True
    )
    actual, actual_opt, actual_meta = load_checkpoint(split, 2, "cpu", load_optimizer=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual_opt["param_groups"] == expected_opt["param_groups"]
    torch.testing.assert_close(actual_opt["state"], expected_opt["state"], rtol=0, atol=0)
    assert not torch.equal(actual["lm_head.weight"], sft_weights["lm_head.weight"])
    assert actual_meta["dataloader_state_dict"] == expected_meta["dataloader_state_dict"]
    for key in ("current_kl_coef", "completed_updates", "rollout_batches_consumed"):
        assert actual_meta["loop_state"][key] == expected_meta["loop_state"][key]
    run_rl("rl-invalid-loss", invalid_loss=True)
