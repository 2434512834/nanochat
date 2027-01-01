"""Run the audited single-GPU Dense BASE/SFT campaign on prepared LCCC Parquet."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from scripts.run_training import ROOT, command, positive


def file_digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sealed_inputs(suite, policy, audit):
    if policy is None and audit is None:
        return suite or ROOT / "eval/zh_capability_dev_v1.jsonl", None
    if not (suite and policy and audit):
        raise ValueError("Formal quality requires --suite, --quality-policy and --split-audit")
    digest = file_digest(suite)
    development = ("zh_capability_dev_v1.jsonl", "zh_transfer_dev_v1.jsonl")
    if any(digest == file_digest(ROOT / "eval" / name) for name in development):
        raise ValueError("A development suite cannot be used as a sealed quality suite")
    data = json.loads(policy.read_text(encoding="utf-8"))
    if data.get("suite_sha256") != digest:
        raise ValueError("The sealed suite does not match the quality policy SHA256")
    file_digest(audit)
    return suite, data


def data_digest(root):
    import pyarrow.parquet as pq
    from data.parquet.quality import remaining_cross_split_count

    manifest_path = root / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    report = manifest.get("quality_report", {}).get("exact_duplicates", {})
    if (not isinstance(report, dict) or not report.get("session_isolation") or report.get("policy") != manifest.get("duplicate_policy")
            or remaining_cross_split_count(report) != 0):
        raise ValueError("LCCC requires session isolation and zero remaining exact cross-split duplicates")
    digest = hashlib.sha256(raw)
    for split in ("train", "val", "test"):
        entry = manifest["splits"][split]
        paths = sorted((root / split).rglob("*.parquet"))
        if not paths or [path.relative_to(root).as_posix() for path in paths] != sorted(entry["shards"]):
            raise ValueError(f"Invalid LCCC Parquet shards for {split}: {root}")
        rows = 0
        for path in paths:
            with pq.ParquetFile(path) as parquet:
                if not {"text", "turns"}.issubset(parquet.schema_arrow.names):
                    raise ValueError(f"{path} requires conversion with --preserve-turns")
                rows += parquet.metadata.num_rows
            digest.update(path.relative_to(root).as_posix().encode())
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        if rows <= 0 or rows != entry["rows"]:
            raise ValueError(f"Invalid row count for {split}: {rows}")
    return digest.hexdigest()


def run(args):
    import fcntl
    import torch
    import yaml

    from nanochat.campaign import Campaign
    from nanochat.run_identity import source_fingerprint
    from nanochat.tokenizer import get_tokenizer, tokenizer_sha256
    from nanochat.tokenizer_config import TokenizerTrainingConfig
    from scripts.dense_budget import capacity

    suite, policy = sealed_inputs(args.suite, args.quality_policy, args.split_audit)
    suite_sha = file_digest(suite)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model, evaluation = config["model"], config["evaluation"]
    backend = model.get("attention_backend", "sdpa")
    context = model["context"]
    tokens = evaluation["tokens"]
    if type(context) is not int or context < 2 or type(tokens) is not int or tokens < context or tokens % context:
        raise ValueError("Evaluation tokens must be a multiple of the training context")
    if args.gpu_budget_hours is not None and (not math.isfinite(args.gpu_budget_hours) or args.gpu_budget_hours <= 0):
        raise ValueError("--gpu-budget-hours must be positive")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Dense campaigns require one visible CUDA GPU with native BF16 support")
    dataset = args.dataset.resolve(strict=True)
    dataset_sha = data_digest(dataset)
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = Campaign(root)
        if args.resume and not (root / "run_manifest.json").is_file():
            raise ValueError("No campaign manifest to resume")
        if not args.resume and (root / "run_manifest.json").exists():
            raise ValueError("Existing campaign, use --resume")
        base_save, sft_save, *_ = capacity(config, args.base_steps, args.sft_steps, shutil.disk_usage(root).free)
        tag = f"lccc-d{model['depth']}-{model['attention']}-{model['ffn_activation']}-{backend}"
        tokenizer = root / "tokenizer"
        env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_TOKENIZER_DIR=str(tokenizer),
                   NANOCHAT_TRAIN_DTYPE="bfloat16", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")

        def call(module, *flags):
            subprocess.run([*command(module), *map(str, flags)], env=env, check=True)

        call("scripts.tok_train", "--config", args.config, "--dataset-path", dataset,
             "--output-dir", tokenizer)
        actual = get_tokenizer(str(tokenizer))
        if actual.get_vocab_size() != TokenizerTrainingConfig.from_mapping(config["tokenizer"]).vocab_size:
            raise ValueError("Trained vocabulary differs from the configured size")
        tokenizer_sha = tokenizer_sha256(actual)
        env["NANOCHAT_TOKENIZER_SHA256"] = tokenizer_sha
        call("eval.tok_eval", "--only-ours", "--splits", "val", "--dataset-path", dataset,
             "--tokenizer-dir", tokenizer, "--tokenizer-sha256", tokenizer_sha)
        if policy:
            call("scripts.pretraining_audit", "--dataset", dataset, "--tokenizer", tokenizer,
                 "--context", context, "--check-lccc-splits", "--output", root / "pretraining-audit.json")
        settings = [file_digest(args.config), suite_sha, str(dataset), base_save, sft_save,
                    file_digest(args.split_audit) if args.split_audit else None,
                    file_digest(ROOT / "uv.lock"), args.reserve_seconds, args.expected_step_seconds]
        settings_sha = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
        with campaign.locked():
            campaign.open(mode="resume" if args.resume else "fresh", model_tag=tag,
                          base_steps=args.base_steps, sft_steps=args.sft_steps,
                          settings_sha256=settings_sha, dataset_sha256=dataset_sha,
                          tokenizer_sha256=tokenizer_sha, source_sha256=source_fingerprint(ROOT)["sha256"],
                          quality_policy=policy, gpu_budget_hours=args.gpu_budget_hours)
            env.update(NANOCHAT_RUN_ID=campaign.manifest["run_id"], NANOCHAT_DATASET_SHA256=dataset_sha)
        common = ["--device-type=cuda", f"--model-tag={tag}", f"--attention-backend={backend}"]
        train = [*common, f"--max-seq-len={context}", "--device-batch-size=1",
                 f"--total-batch-size={context}", f"--eval-tokens={tokens}", "--save-every-seconds=0",
                 "--reject-cross-split-duplicates"]
        if args.gpu_budget_hours is not None:
            train += [f"--gpu-budget-hours={args.gpu_budget_hours}", f"--budget-reserve-seconds={args.reserve_seconds}",
                      f"--budget-expected-step-seconds={args.expected_step_seconds}"]
        eval_base = [*common, "--dataset-path", dataset, "--device-batch-size=1", f"--split-tokens={tokens}"]

        def charge(stage, module, *options):
            reserve = []
            if stage in ("base", "sft"):
                reserve = [f"--reserve-seconds={args.reserve_seconds}",
                           f"--expected-step-seconds={args.expected_step_seconds}"]
            call("scripts.campaign", "charge", "--run-dir", root, f"--stage={stage}",
                 *reserve, "--", *command(module), *options)

        previous = None
        for _ in range(12):
            with campaign.locked():
                action, step = campaign.next_action()
            if (action, step) == previous:
                raise ValueError(f"Campaign made no progress at {action} {step}")
            previous = action, step
            if action == "done":
                break
            if action == "base_train":
                options = [f"--{key.replace('_', '-')}={model[key]}" for key in
                           ("depth", "aspect_ratio", "head_dim", "attention", "ffn_activation",
                            "ffn_expansion", "ffn_hidden_dim", "ffn_align") if key in model]
                resume = [] if step is None else [f"--resume-from-step={step}"]
                isolation = "--independent-documents" if model.get("independent_documents", True) else "--no-independent-documents"
                charge("base", "scripts.base_train", *train, *options, *resume,
                       "--dataset-path", dataset, isolation, "--window-pattern=L",
                       f"--num-iterations={args.base_steps}", "--warmup-steps=2", "--timing-warmup-steps=2",
                       f"--eval-every={10 if base_save == 5 else base_save}", f"--save-every={base_save}",
                       "--core-metric-every=-1", "--sample-every=-1")
            elif action == "base_eval":
                options = [*eval_base, f"--step={step}", "--eval=bpb", "--bpb-breakdown"]
                charge("base_eval", "eval.base_eval", *options)
                charge("base_eval", "eval.base_eval", *options, "--split=test")
                with campaign.locked():
                    campaign.load()
                    campaign.record_evaluation("base_eval", campaign.find_base_report(split="test"))
            elif action == "chat_sft":
                source = f"--model-step={args.base_steps}" if step is None else f"--resume-step={step}"
                charge("sft", "scripts.chat_sft", *train, source, "--sft-dataset-path", dataset,
                       f"--isolate-conversations={int(model.get('independent_documents', True))}",
                       f"--num-iterations={args.sft_steps}", f"--sft-test-tokens={tokens}",
                       f"--sparse-lm-head-capacity={config.get('sft', {}).get('sparse_lm_head_capacity', 0)}",
                       f"--eval-every={evaluation.get('sft_every', 2)}",
                       f"--min-val-examples={evaluation.get('sft_min_examples', 16)}",
                       f"--min-val-targets={evaluation.get('sft_min_targets', 512)}",
                       f"--min-val-task-examples={evaluation.get('sft_min_task_examples', 8)}",
                       f"--early-stop-patience={evaluation.get('sft_early_stop_patience', 0)}",
                       "--chatcore-every=-1", f"--save-every={sft_save}",
                       *(["--verify-rl-holdout"] if args.verify_rl_holdout else []))
            elif action == "sft_eval":
                report = root / "eval" / f"sft_dev_step{step}_{uuid4().hex}.json"
                audit = [f"--split-audit-report={args.split_audit}"] if args.split_audit else []
                charge("sft_eval", "eval.fixed_eval", *common, "--source=sft", f"--step={step}",
                       "--suite", suite, f"--suite-sha256={suite_sha}", f"--train-dataset-dir={dataset}",
                       *audit, "--max-new-tokens=64", "--tools=off", "--output", report)
                with campaign.locked():
                    campaign.load()
                    campaign.record_evaluation("sft_eval", report)
            elif action == "accept":
                call("scripts.campaign", "accept", "--run-dir", root, *(["--require-quality"] if policy else []))
            else:
                raise ValueError(f"Unknown campaign action: {action}")
        else:
            raise ValueError("Campaign exceeded its bounded transition count")
        acceptance = json.loads((root / "acceptance.json").read_text(encoding="utf-8"))
        if (not acceptance["resumable"] or not acceptance["inferable"]
                or (policy is not None and acceptance["quality_passed"] is not True)):
            raise ValueError("Campaign acceptance gates failed")
        step = acceptance["checkpoints"]["sft"]["step"]
        if args.public_eval:
            call("eval.base_eval", *eval_base, f"--step={args.base_steps}", "--eval=core,sample")
            call("eval.chat_eval", *common, "--source=sft", f"--step={step}", "--batch-size=1")
        call("scripts.chat_cli", *common, "--source=sft", f"--step={step}", "--prompt", args.prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="verified LCCC Parquet directory")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training/4060.yaml")
    parser.add_argument("--base-steps", type=positive, required=True)
    parser.add_argument("--sft-steps", type=positive, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--quality-policy", type=Path)
    parser.add_argument("--split-audit", type=Path)
    parser.add_argument("--gpu-budget-hours", type=float)
    parser.add_argument("--reserve-seconds", type=positive, default=300)
    parser.add_argument("--expected-step-seconds", type=positive, default=300)
    parser.add_argument("--verify-rl-holdout", action="store_true")
    parser.add_argument("--public-eval", action="store_true")
    parser.add_argument("--prompt", default="你好，今天过得怎么样？")
    args = parser.parse_args()
    try:
        run(args)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        return error.returncode


if __name__ == "__main__":
    raise SystemExit(main())
