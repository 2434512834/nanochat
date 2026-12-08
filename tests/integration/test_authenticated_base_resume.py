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
    _run_base(tmp_path, data, audit, "interrupted", restart=True)
    continuous = tmp_path / "base_checkpoints" / "continuous"
    final_step = 3 if cap is None else 2
    expected, expected_optim, expected_meta = load_checkpoint(
        continuous, final_step, "cpu", load_optimizer=True
    )
    actual, actual_optim, actual_meta = load_checkpoint(split, final_step, "cpu", load_optimizer=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual_optim["param_groups"] == expected_optim["param_groups"]
    torch.testing.assert_close(actual_optim["state"], expected_optim["state"], rtol=0, atol=0)
    for key in ("dataloader_state_by_rank", "training_data_stream", "training_contract"):
        assert key in actual_meta
        assert actual_meta[key] == expected_meta[key]
    if cap is not None:
        assert actual_meta["training_horizon_source"] == "max_train_tokens"
        assert actual_meta["target_training_tokens"] == cap
        assert actual_meta["loop_state"]["total_training_tokens_seen"] == 96
        assert not (split / "meta_000003.json").exists()


def test_base_does_not_advance_with_zero_global_supervision(tmp_path):
    data, audit = _build_fixture(tmp_path)
    _run_base(
        tmp_path, data, audit, "zero-supervision",
        extra_args=("--early-position-loss-weight", "0", "--early-position-loss-fraction", "1"),
        expected_error="requires positive, finite global supervision weight",
    )
    output = tmp_path / "base_checkpoints" / "zero-supervision"
    assert not list(output.glob("meta_*.json"))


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


def _run_stage(root, command, args, **environment):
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
    assert result.returncode == 0, result.stdout + result.stderr


def test_sft_checkpoint_before_first_validation_can_resume(tmp_path):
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
        *common, "--model-source", "base", "--model-tag", "sft-parent", "--model-step", "3",
        "--output-model-tag", "sft-interrupted", "--load-optimizer", "0",
    ])
    directory = tmp_path / "chatsft_checkpoints" / "sft-interrupted"
    _, _, first = load_checkpoint(directory, 1, "cpu")
    assert first["val_bpb"] is None
    assert first["min_val_bpb"] is None
    assert first["loop_state"]["min_val_bpb"] is None
    assert first["best_step"] is None
    assert not (directory / "meta_000002.json").exists()

    _run_stage(tmp_path, ["-m", "scripts.sft.chat_sft"], [
        *common, "--model-source", "sft", "--model-tag", "sft-interrupted",
        "--model-step", "1", "--load-optimizer", "1", "--resume",
    ])
    _, _, final = load_checkpoint(directory, 2, "cpu")
    assert final["completed_updates"] == 2
    assert final["val_bpb"] is not None
    assert final["best_step"] == 2


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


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
def test_cpu_base_sft_rl_pipeline_and_rl_replay_after_skipped_rollout(tmp_path):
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

    def run_rl(tag, *, resume=False, stop=False):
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
        _run_stage(
            tmp_path,
            ["-c", _RL_WORKER],
            args,
            A30_RL_TRAIN=str(train_rl),
            A30_RL_TRACE=str(trace),
            A30_RL_INTERRUPT=str(int(stop)),
        )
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
