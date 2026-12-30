"""Run a paired reasoning SFT experiment and score its sealed test separately."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import pyarrow.parquet as pq
import torch
import yaml

from data.arithmetic_keys import expression_keys, row_keys
from data.reasoning_corpus import load_manifest, load_split, normalize_prompt
from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.dataset import fingerprint_parquet_files, get_parquet_paths
from nanochat.ffn import resolve_ffn_width
from eval.fixed_scoring import compare_reports, sha256_file
from nanochat.run_identity import _write_json_atomic
from nanochat.training_config import DEFAULT_VOCAB_SIZE, head_layout
from scripts.training_result import _completed_checkpoint


ROOT = Path(__file__).resolve().parents[1]
MODEL_TAG = "reasoning"
RUN_VERSION = 1


@dataclass(frozen=True)
class RunConfig:
    device: str
    compute_dtype: str
    seed: int
    depth: int
    aspect_ratio: int
    head_dim: int
    ffn_hidden_dim: int
    context: int
    batch_size: int
    base_steps: int
    sft_steps: int
    sft_accumulation: int
    eval_tokens: int
    max_new_tokens: int
    tokenizer_max_chars: int
    answer_weights: tuple[float, ...]
    vocab_size: int = DEFAULT_VOCAB_SIZE
    sft_save_every: int = 1
    require_pinned_tokenizer: bool = False

    def validate(self):
        sizes = (self.depth, self.aspect_ratio, self.head_dim, self.ffn_hidden_dim, self.context,
                 self.batch_size, self.base_steps, self.sft_steps, self.sft_accumulation,
                 self.eval_tokens, self.max_new_tokens, self.tokenizer_max_chars, self.vocab_size,
                 self.sft_save_every)
        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError("Model sizes, budgets and step counts must be positive integers")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        if self.device not in ("cuda", "cpu") or self.compute_dtype not in ("bfloat16", "float32"):
            raise ValueError("This runner supports CUDA or CPU with an explicit BF16 or FP32 policy")
        if self.device == "cpu" and self.compute_dtype != "float32":
            raise ValueError("CPU experiments require float32")
        _, heads, kv_heads = head_layout(self.depth, self.aspect_ratio, self.head_dim, 2)
        if heads <= kv_heads or self.ffn_hidden_dim % 128:
            raise ValueError("GQA needs more query than KV heads; FFN width must be aligned to 128")
        microbatch = self.batch_size * self.context
        if (self.context < 2 or self.max_new_tokens >= self.context
                or self.eval_tokens < microbatch or self.eval_tokens % microbatch):
            raise ValueError("Generation must fit the context and eval tokens must cover whole microbatches")
        if (not self.answer_weights or any(type(weight) not in (int, float) or not math.isfinite(weight)
                                           or weight <= 0 or weight == 1 for weight in self.answer_weights)
                or len(set(self.answer_weights)) != len(self.answer_weights)):
            raise ValueError("Supply distinct positive weighted-arm values different from the uniform baseline")


def read_config(path):
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or not isinstance(values.get("answer_weights"), list):
        raise ValueError("Expected a configuration mapping with an answer_weights list")
    # Store only the resolved integer so existing experiment identities stay stable.
    width, _, _ = head_layout(values["depth"], values["aspect_ratio"], values["head_dim"], 2)
    values["ffn_hidden_dim"] = resolve_ffn_width(
        width, "swiglu", hidden=values.get("ffn_hidden_dim"), expansion=values.pop("ffn_expansion", None))
    config = RunConfig(**(values | {"answer_weights": tuple(values["answer_weights"])}))
    config.validate()
    return config


def run_module(root, log_path, module, *arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    env = os.environ.copy()
    env.pop("NANOCHAT_RUN_ID", None)
    env.update(NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1",
               PYTHONUNBUFFERED="1", WANDB_MODE="disabled")
    print(f"{module} → {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as stream:
        print(json.dumps(command, ensure_ascii=False), file=stream, flush=True)
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def check_pretrain_overlap(paths, rows):
    """Check text identities and explicit binary integer operations in Base documents."""
    rows = list(rows)
    raw = {row["prompt"]: row["sample_id"] for row in rows}
    prompts = {normalize_prompt(row["prompt"]): row["sample_id"] for row in rows}
    structured = {}
    unparsed = []
    for row in rows:
        keys = row_keys(row)
        if not keys:
            unparsed.append(row["sample_id"])
        structured.update((key, row["sample_id"]) for key in keys)
    documents = equations = documents_without_parsed_equations = 0
    for path in paths:
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(batch_size=4096, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if not isinstance(text, str):
                        continue
                    documents += 1
                    sample = raw.get(text) or prompts.get(normalize_prompt(text))
                    if sample is not None:
                        raise ValueError(f"Held-out prompt {sample!r} occurs in Base training shard {path}")
                    keys = set(expression_keys(text)) if structured else set()
                    equations += len(keys)
                    documents_without_parsed_equations += not keys
                    if overlap := keys & structured.keys():
                        sample = structured[min(overlap)]
                        raise ValueError(f"Held-out arithmetic operation {sample!r} occurs in Base training shard {path}")
    return {"documents_scanned": documents, "parsed_operations": equations,
            "documents_without_parsed_operations": documents_without_parsed_equations,
            "unparsed_probe_ids": unparsed,
            "scope": "raw text, normalized text and explicit binary integer operations"}


def require_finite(value, label):
    if torch.is_tensor(value):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise ValueError(f"Non-finite tensor in {label}")
    elif isinstance(value, dict):
        for key, item in value.items():
            require_finite(item, f"{label}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite(item, f"{label}/{index}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite scalar in {label}")


def verify_completed(run_dir, stage, planned_step, vocab_size):
    step, metadata, _ = _completed_checkpoint(run_dir, MODEL_TAG, stage)
    if step != planned_step:
        raise ValueError(f"{stage} stopped at step {step}, expected {planned_step}")
    family = "base_checkpoints" if stage == "base" else "chatsft_checkpoints"
    weights, optimizer, verified, tokenizer = load_checkpoint_with_tokenizer(
        run_dir / family / MODEL_TAG, step, "cpu", load_optimizer=True,
    )
    if verified["checkpoint_id"] != metadata["checkpoint_id"] or optimizer is None:
        raise ValueError(f"{stage} checkpoint identity changed or optimizer state is absent")
    require_finite(weights, f"{stage} model")
    require_finite(optimizer, f"{stage} optimizer")
    config = metadata["model_config"]
    if config["ffn_activation"] != "swiglu" or tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(f"{stage} does not use the configured SwiGLU and {vocab_size}-token vocabulary")
    return metadata


def exposure_sha256(metadata):
    """Bind the prepared token stream, consumed examples and final sampler cursor across arms."""
    resume = metadata["sft_resume"]
    exposure = {
        "data_fingerprint": resume["data_fingerprint"],
        "rank_states": [{key: state[key] for key in ("rank", "packer", "committed_counts", "committed_item_targets")}
                        for state in resume["rank_states"]],
        "targets": resume["committed_targets"],
    }
    payload = json.dumps(exposure, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluate(run_dir, corpus_dir, split, step, output, log, *, config, checkpoint_id, manifest_sha, rows):
    if not output.exists():
        run_module(run_dir, log, "eval.reasoning_eval", "--corpus-dir", corpus_dir, "--split", split,
                   "--source", "sft", "--model-tag", MODEL_TAG, "--step", step, "--output", output,
                   "--max-new-tokens", config["max_new_tokens"], "--device-type", config["device"],
                   "--compute-dtype", config["compute_dtype"], "--attention-backend", "sdpa",
                   "--tools", "off", "--temperature", 0, "--seed", config["seed"],
                   "--corpus-manifest-sha256", manifest_sha)
    report = json.loads(output.read_text(encoding="utf-8"))
    identity, settings = report["model"], report["protocol"]["settings"]
    if (identity["checkpoint_id"] != checkpoint_id or identity["step"] != step
            or settings["split"] != split or settings["corpus_manifest_sha256"] != manifest_sha
            or settings["device_type"] != config["device"]
            or settings["compute_dtype"] != f"torch.{config['compute_dtype']}"
            or settings["attention_backend"] != "sdpa" or settings["max_steps"] is not None
            or settings["generation"]["max_new_tokens"] != config["max_new_tokens"]
            or settings["generation"]["enable_tools"] or settings["generation"]["temperature"] != 0
            or settings["generation"]["seed"] != config["seed"]
            or settings["mode_filter"] is not None or settings["history"] != "self"):
        raise ValueError(f"Evaluation report does not match the frozen checkpoint, corpus or settings: {output}")
    item_ids = [item["sample_id"] for item in report["items"]]
    if len(item_ids) != len(rows) or set(item_ids) != {row["sample_id"] for row in rows}:
        raise ValueError(f"Evaluation report does not contain exactly the pinned split's items: {output}")
    return report


def paired_complete_success(baseline, candidate):
    def adapt(report):
        return {"protocol": report["protocol"], "items": [
            {"id": item["sample_id"], "domain": item["task"], "slice": item["slice"],
             "family_id": item["group_id"], "answer": item["answer"], "scoring_rule": item["output_mode"],
             "normalized_correct": item["complete_success"]}
            for item in report["items"]
        ]}
    return compare_reports(adapt(baseline), adapt(candidate))


def train(args):
    cfg = read_config(args.config)
    config = asdict(cfg)
    run_dir = args.run_dir.resolve()
    pretrain_data, corpus = args.pretrain_data.resolve(), args.corpus_dir.resolve()
    if any(run_dir.is_relative_to(path) for path in (pretrain_data, corpus)):
        raise ValueError("The experiment directory must be outside the immutable input bundles")
    manifest_sha = sha256_file(corpus / "manifest.json")
    manifest = load_manifest(corpus, expected_sha256=manifest_sha)
    train_rows = load_split(corpus, "train", expected_manifest_sha256=manifest_sha)
    dev_rows = load_split(corpus, "dev", expected_manifest_sha256=manifest_sha, check_teacher=False)
    paths = get_parquet_paths("train", pretrain_data)
    check_pretrain_overlap(paths, dev_rows)
    train_sha = fingerprint_parquet_files(paths)
    run_dir.mkdir(parents=True, exist_ok=False)
    base_dir = run_dir / "base"
    base_dir.mkdir()
    common = ("--device-type", cfg.device, "--compute-dtype", cfg.compute_dtype,
              "--attention-backend", "sdpa", "--model-tag", MODEL_TAG,
              "--device-batch-size", cfg.batch_size, "--max-seq-len", cfg.context,
              "--eval-tokens", cfg.eval_tokens)
    microbatch = cfg.batch_size * cfg.context
    from nanochat.tokenizer import RustBPETokenizer
    from nanochat.checkpoint_manager import tokenizer_sha256
    source = os.getenv("NANOCHAT_TOKENIZER_DIR")
    expected = os.getenv("NANOCHAT_TOKENIZER_SHA256")
    if bool(source) != bool(expected) or (cfg.require_pinned_tokenizer and not source):
        raise ValueError("Provide both NANOCHAT_TOKENIZER_DIR and NANOCHAT_TOKENIZER_SHA256")
    if source:
        tokenizer = RustBPETokenizer.from_directory(source, expected_sha256=expected)
        tokenizer.save(base_dir / "tokenizer")
    else:
        run_module(base_dir, base_dir / "tokenizer.log", "scripts.tok_train", "--dataset-path", pretrain_data,
                   "--vocab-size", cfg.vocab_size, "--max-chars", cfg.tokenizer_max_chars, "--seed", cfg.seed)
        tokenizer = RustBPETokenizer.from_directory(base_dir / "tokenizer")
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != cfg.vocab_size:
        raise ValueError(f"Tokenizer reached {actual_vocab_size} of {cfg.vocab_size} requested tokens. "
                         "Provide a larger tokenizer training sample or set vocab_size to a supported size.")
    run_module(base_dir, base_dir / "train.log", "scripts.base_train", *common,
               "--dataset-path", pretrain_data, "--depth", cfg.depth, "--aspect-ratio", cfg.aspect_ratio,
               "--head-dim", cfg.head_dim, "--attention", "gqa-2", "--window-pattern", "L",
               "--ffn-activation", "swiglu", "--ffn-hidden-dim", cfg.ffn_hidden_dim,
               "--embedding-precision", "C", "--model-seed", cfg.seed, "--data-shuffle-seed", cfg.seed,
               "--num-iterations", cfg.base_steps, "--total-batch-size", microbatch,
               "--warmup-steps", 0,
               "--packing-buffer-size", 32, "--core-metric-every=-1", "--sample-every=-1", "--eval-final-only")
    base_checkpoint_id = verify_completed(base_dir, "base", cfg.base_steps, cfg.vocab_size)["checkpoint_id"]
    shared_admission = run_dir / "sft_admission"
    shared_admission.mkdir()
    arms = []
    dev_reports = {}
    for index, weight in enumerate((1, *cfg.answer_weights)):
        name = "uniform" if index == 0 else f"weighted-{index}"
        arm = run_dir / name
        arm.mkdir()
        for asset in ("base_checkpoints", "tokenizer"):
            (arm / asset).symlink_to(base_dir / asset, target_is_directory=True)
        (arm / "sft_admission").symlink_to(shared_admission, target_is_directory=True)
        mode = () if index == 0 else ("--loss-mode=token_weighted", f"--region-loss-weight=answer={weight}")
        run_module(arm, arm / "train.log", "scripts.chat_sft", *common, *mode,
                   "--reasoning-corpus", corpus, "--sft-shuffle-seed", cfg.seed,
                   "--model-step", cfg.base_steps, "--load-optimizer", 0, "--num-iterations", cfg.sft_steps,
                   "--total-batch-size", microbatch * cfg.sft_accumulation, "--sparse-lm-head-capacity", 0,
                   "--sft-test-tokens", 0, "--chatcore-every=-1", "--eval-every=-1", "--save-every", cfg.sft_save_every,
                   "--min-val-examples", 1, "--min-val-targets", 1, "--min-val-task-examples", 1,
                   "--early-stop-patience", 0)
        metadata = verify_completed(arm, "sft", cfg.sft_steps, cfg.vocab_size)
        checkpoint_id, exposure = metadata["checkpoint_id"], exposure_sha256(metadata)
        if arms and exposure != arms[0]["exposure_sha256"]:
            raise ValueError("The SFT arms consumed different supervised data under the paired experiment")
        report = evaluate(arm, corpus, "dev", cfg.sft_steps, arm / "dev.json", arm / "dev.log",
                          config=config, checkpoint_id=checkpoint_id, manifest_sha=manifest_sha, rows=dev_rows)
        arms.append({"name": name, "answer_weight": weight, "checkpoint_id": checkpoint_id,
                     "exposure_sha256": exposure, "dev": report["summary"]})
        dev_reports[name] = report
    selected = max(arms, key=lambda arm: arm["dev"]["complete_success_rate"])
    _write_json_atomic(run_dir / "selection.json", {
        "version": RUN_VERSION, "config": config, "pretrain_data": str(pretrain_data),
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "pretrain_train_sha256": train_sha, "development_corpus": str(corpus),
        "publication_id": manifest["publication_id"], "development_manifest_sha256": manifest_sha,
        "base_checkpoint_id": base_checkpoint_id,
        "train_rows": len(train_rows), "dev_rows": len(dev_rows), "arms": arms,
        "selected": selected["name"], "selection_rule": "dev.complete_success_rate; ties favor the first arm",
        "paired_dev_complete_success": {name: paired_complete_success(dev_reports["uniform"], report)
                                        for name, report in dev_reports.items() if name != "uniform"},
    })


def score_test(args):
    run_dir, corpus = args.run_dir.resolve(), args.sealed_corpus.resolve()
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    if selection["version"] != RUN_VERSION:
        raise ValueError("Unsupported experiment selection version")
    sealed_sha = sha256_file(corpus / "manifest.json")
    if load_manifest(corpus, expected_sha256=sealed_sha)["publication_id"] != selection["publication_id"]:
        raise ValueError("Sealed corpus does not belong to the development publication")
    test_rows = load_split(corpus, "test", expected_manifest_sha256=sealed_sha, check_teacher=False)
    paths = get_parquet_paths("train", selection["pretrain_data"])
    if fingerprint_parquet_files(paths) != selection["pretrain_train_sha256"]:
        raise ValueError("Base training shards changed since the paired experiment")
    check_pretrain_overlap(paths, test_rows)
    report_path = run_dir / "test.json"
    with FileLock(str(run_dir / ".test.lock"), timeout=0):
        if report_path.exists():
            raise ValueError(f"Sealed results already published: {report_path}")
        reports = {}
        count = selection["config"]["sft_steps"]
        # Older selection files did not record the fixed 13,000-token vocabulary.
        vocab_size = selection["config"].get("vocab_size", 13_000)
        for arm in selection["arms"]:
            name = arm["name"]
            if name in ("uniform", selection["selected"]):
                metadata = verify_completed(run_dir / name, "sft", count, vocab_size)
                if metadata["checkpoint_id"] != arm["checkpoint_id"]:
                    raise ValueError(f"Selected checkpoint changed since dev scoring: {name}")
                reports[name] = evaluate(run_dir / name, corpus, "test", count, run_dir / name / "test.json",
                                         run_dir / name / "test.log", config=selection["config"],
                                         checkpoint_id=arm["checkpoint_id"], manifest_sha=sealed_sha, rows=test_rows)
        _write_json_atomic(report_path, {"version": RUN_VERSION, "publication_id": selection["publication_id"],
                                        "sealed_manifest_sha256": sealed_sha, "selected": selection["selected"],
                                        "test_rows": len(test_rows),
                                        "arms": {name: report["summary"] for name, report in reports.items()},
                                        "paired_test_complete_success": (
                                            paired_complete_success(reports["uniform"], reports[selection["selected"]])
                                            if len(reports) > 1 else None)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    develop = commands.add_parser("train", help="Train one Base and compare fresh SFT arms on dev")
    develop.add_argument("--config", type=Path, required=True)
    develop.add_argument("--run-dir", type=Path, required=True)
    develop.add_argument("--pretrain-data", type=Path, required=True, help="Local Parquet train and val splits")
    develop.add_argument("--corpus-dir", type=Path, required=True, help="Unsealed reasoning train/dev bundle")
    test = commands.add_parser("test", help="Score only the baseline and the frozen dev winner")
    test.add_argument("--run-dir", type=Path, required=True)
    test.add_argument("--sealed-corpus", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("Launch this workflow as a single process")
    try:
        (train if args.command == "train" else score_test)(args)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"reasoning run: {error}\n")


if __name__ == "__main__":
    main()
