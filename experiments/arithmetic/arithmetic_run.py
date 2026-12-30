"""Run only the capped arithmetic smoke through the formal nanochat entry points."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import shutil

import torch

from data.arithmetic_corpus import ARMS, publish
from data.reasoning_corpus import load_manifest, load_split
from nanochat.chat_protocol import render_supervised_conversation
from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.dataset import fingerprint_parquet_files, get_parquet_paths
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE
from eval.fixed_scoring import sha256_file
from nanochat.reasoning.protocol import REGION_NAMES
from nanochat.run_identity import _write_json_atomic
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_config import head_layout
from experiments.arithmetic.common.dataset import attempt_events
from experiments.arithmetic.common.model import require_device
from scripts.reasoning_run import (
    MODEL_TAG, check_pretrain_overlap, read_config, require_finite, run_module, verify_completed,
)


CONTENT_REGIONS = {"A": {"answer"}, "B": {"reasoning", "answer"},
                   "C": {"plan", "reasoning", "verification", "answer"}}


def problem_keys(rows):
    return [(row["goal"]["operation"], row["facts"]["a"], row["facts"]["b"]) for row in rows]


def check_exposure(records):
    def signature(record):
        return [record["exposure"].get(str(index), 0) for index in range(record["questions"])]

    expected = signature(records[0])
    if min(expected) < 1 or any(signature(record) != expected for record in records):
        raise ValueError("the smoke arms did not commit the same question exposures")
    return expected


def check_tokenizer(base, corpus, cohort, config):
    tokenizer = RustBPETokenizer.from_directory(base / "tokenizer")
    examples = (arm + "\n" + text for arm, text in (
        ("中文算式", "计算 -12.50 + 3 × 2 ÷ (-4)"),
        ("推理协议", "【拆解】\n【推导】\n【校验】\n【答案】"),
    ))
    if tokenizer.get_vocab_size() != config.vocab_size or not all(
            tokenizer.decode(tokenizer.encode(text)) == text for text in examples):
        raise ValueError("tokenizer vocabulary or exact Chinese/notation roundtrip failed")
    stats = {}
    for arm in ARMS:
        development = corpus / arm / "development"
        train = load_split(development, "train")
        current = load_split(cohort / arm / "development", "train")
        rows = train + load_split(development, "dev", check_teacher=False) + load_split(corpus / arm / "sealed_test", "test", check_teacher=False)
        lengths = []
        supervision = {}
        for row in rows:
            ids, _, regions = render_supervised_conversation(tokenizer, row)
            if len(ids) > config.context + 1:
                raise ValueError(f"complete rendered sample exceeds context: {row['sample_id']}")
            if len(tokenizer.render_for_completion(row)) + config.max_new_tokens > config.context:
                raise ValueError(f"generation would exceed context: {row['sample_id']}")
            actual = {REGION_NAMES[index] for index in regions} & {"plan", "reasoning", "verification", "answer"}
            if actual != CONTENT_REGIONS[arm]:
                raise ValueError(f"incorrect supervised sections: {row['sample_id']}")
            lengths.append(len(ids))
            supervision[row["sample_id"]] = len(ids)
        lengths.sort()
        cohort_length = sum(supervision[row["sample_id"]] for row in current)
        if cohort_length > config.context + 1:
            raise ValueError(f"smoke cohort {arm} cannot fit into a single packed row: {cohort_length} tokens")
        stats[arm] = {"count": len(lengths), "p50": lengths[(len(lengths) - 1) // 2],
                      "p95": lengths[(95 * len(lengths) - 1) // 100], "max": lengths[-1],
                      "cohort_packed_tokens": cohort_length}
    return {"vocab_size": tokenizer.get_vocab_size(), "special_tokens": len(tokenizer.get_special_tokens()),
            "roundtrip": True, "lengths": stats}


def share_assets(base, arm):
    arm.mkdir()
    for asset in ("base_checkpoints", "tokenizer"):
        (arm / asset).symlink_to(base / asset, target_is_directory=True)


def sft_dir(arm):
    return arm / "chatsft_checkpoints" / MODEL_TAG


def load_state(arm, step, *, base=False):
    directory = arm / "base_checkpoints" / MODEL_TAG if base else sft_dir(arm)
    return load_checkpoint_with_tokenizer(directory, step, "cpu", load_optimizer=True)[:3]


def updates(path, metadata):
    return [row for row in attempt_events(path, metadata) if row["event"] == "update"]


def training_stats(log):
    text = log.read_text(encoding="utf-8")
    peaks = re.findall(r"allocated: ([\d.]+)\s*MiB[^\n]*reserved: ([\d.]+)\s*MiB", text, re.IGNORECASE)
    return {"cuda_peak_mib": {"allocated": float(peaks[-1][0]), "reserved": float(peaks[-1][1])} if peaks else None,
            "step_progress": [line for line in text.splitlines() if re.search(r"\bstep\s+\d+.*tok/sec", line, re.I)],
            "timing": [line for line in text.splitlines() if "first_update" in line or "Timing (" in line]}


def assert_equal_states(continuous, resumed):
    expected_weights, expected_optimizer, expected_meta = continuous
    actual_weights, actual_optimizer, actual_meta = resumed
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert_optimizer_equal(actual_optimizer, expected_optimizer)
    fields = ("rng", "packer", "committed_counts", "committed_item_targets", "backward_counts")
    for field in fields:
        if actual_meta["sft_resume"]["rank_states"][0][field] != expected_meta["sft_resume"]["rank_states"][0][field]:
            raise ValueError(f"resumed SFT changes {field}")


def assert_optimizer_equal(actual, expected, path="optimizer"):
    """Compare tensor slots and the non-tensor optimizer settings exactly."""
    if type(actual) is not type(expected):
        raise ValueError(f"resumed SFT changes type of {path}")
    if torch.is_tensor(expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=f"resumed SFT changes {path}")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"resumed SFT changes keys of {path}")
        for key, value in expected.items():
            assert_optimizer_equal(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise ValueError(f"resumed SFT changes length of {path}")
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected, strict=True)):
            assert_optimizer_equal(actual_value, expected_value, f"{path}/{index}")
    elif actual != expected:
        raise ValueError(f"resumed SFT changes {path}")


def sft_arguments(config, common, corpus):
    return (*common, "--reasoning-corpus", corpus, "--sft-shuffle-seed", config.seed,
            "--num-iterations", config.sft_steps, "--load-optimizer", 0,
            "--total-batch-size", config.batch_size * config.context * config.sft_accumulation,
            "--sparse-lm-head-capacity", 0, "--sft-packing-policy", "epoch_first",
            "--sft-test-tokens", 0,
            "--chatcore-every=-1", "--eval-every=-1", "--save-every", 1, "--min-val-examples", 1,
            "--min-val-targets", 1, "--min-val-task-examples", 1, "--early-stop-patience", 0)


def train_smoke(config, inputs, pretrain, root):
    if (config.base_steps, config.sft_steps, config.batch_size, config.sft_accumulation) != (3, 2, 1, 2):
        raise ValueError("the arithmetic smoke runner is capped at BASE=3 and SFT=2, B=1, accumulation=2")
    require_device(config.device)
    root.mkdir(parents=True, exist_ok=False)
    manifest_path = root / "run_manifest.json"
    manifest = {"schema_version": 1, "run_id": root.name, "status": "running", "config": asdict(config),
                "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "training_flops_estimator": LEGACY_FLOPS_ESTIMATE,
                "layout_width_query_kv": head_layout(config.depth, config.aspect_ratio, config.head_dim, 2)}
    _write_json_atomic(manifest_path, manifest)
    try:
        _run(config, inputs, pretrain, root, manifest)
    except Exception as error:
        _write_json_atomic(manifest_path, manifest | {"status": "blocked", "error": str(error)})
        raise
    _write_json_atomic(manifest_path, manifest | {"status": "completed"})


def _run(config, inputs, pretrain, root, manifest):
    corpus, cohort = root / "corpus-v1", root / "smoke-cohort"
    manifest["full_publication"] = publish(inputs, corpus, seed=config.seed)
    manifest["smoke_publication"] = publish(inputs, cohort, seed=config.seed, smoke=True)
    manifest["source_manifest_sha256"] = sha256_file(corpus / "audit" / "source_manifest.json")
    paths = get_parquet_paths("train", pretrain)
    base_text_check = [*load_split(corpus / "A" / "development", "train"),
                       *load_split(corpus / "A" / "development", "dev", check_teacher=False),
                       *load_split(corpus / "A" / "sealed_test", "test", check_teacher=False)]
    overlap = check_pretrain_overlap(paths, base_text_check)
    manifest["pretrain"] = {"path": str(pretrain), "train_sha256": fingerprint_parquet_files(paths),
                           "overlap_audit": overlap}
    base = root / "base"
    base.mkdir()
    common = ("--device-type", config.device, "--compute-dtype", config.compute_dtype, "--attention-backend", "sdpa",
              "--model-tag", MODEL_TAG, "--device-batch-size", config.batch_size, "--max-seq-len", config.context,
              "--eval-tokens", config.eval_tokens)
    run_module(base, base / "tokenizer.log", "scripts.tok_train", "--dataset-path", pretrain,
               "--vocab-size", config.vocab_size, "--max-chars", config.tokenizer_max_chars, "--seed", config.seed)
    manifest["tokenizer"] = check_tokenizer(base, corpus, cohort, config)
    manifest["tokenizer"]["training_manifest_sha256"] = sha256_file(base / "tokenizer" / "training_manifest.json")
    _write_json_atomic(root / "run_manifest.json", manifest)
    run_module(base, base / "train.log", "scripts.base_train", *common,
               "--dataset-path", pretrain, "--depth", config.depth, "--aspect-ratio", config.aspect_ratio,
               "--head-dim", config.head_dim, "--attention", "gqa-2", "--window-pattern", "L",
               "--ffn-activation", "swiglu", "--ffn-hidden-dim", config.ffn_hidden_dim, "--embedding-precision", "C",
               "--model-seed", config.seed, "--data-shuffle-seed", config.seed, "--num-iterations", config.base_steps,
               "--total-batch-size", config.batch_size * config.context,
               "--warmup-steps", 0, "--packing-buffer-size", 32,
               "--core-metric-every=-1", "--sample-every=-1", "--eval-final-only")
    base_metadata = verify_completed(base, "base", config.base_steps, config.vocab_size)
    base_weights, _, _ = load_state(base, config.base_steps, base=True)
    base_updates = updates(base / "base_checkpoints" / MODEL_TAG, base_metadata)
    if len(base_updates) != config.base_steps:
        raise ValueError("BASE update ledger does not match the capped budget")
    require_finite(base_updates, "BASE updates")
    with torch.device("meta"):
        flops_per_token = GPT(GPTConfig(**base_metadata["model_config"])).estimate_flops()
    manifest["base"] = {"checkpoint_id": base_metadata["checkpoint_id"], "updates": base_updates,
                        "supervised_tokens": sum(event["valid_targets"] for event in base_updates),
                        "estimated_update_flops": flops_per_token * sum(event["nominal_tokens"] for event in base_updates),
                        "model_sha256": sha256_file(base / "base_checkpoints" / MODEL_TAG / f"model_{config.base_steps:06d}.pt"),
                        **training_stats(base / "train.log")}
    manifest["arms"] = {}
    expected_problems = None
    for arm in ARMS:
        development = cohort / arm / "development"
        rows = load_split(development, "train")
        current_problems = problem_keys(rows)
        if expected_problems is not None and current_problems != expected_problems:
            raise ValueError("experiment arms differ in training question order")
        expected_problems = current_problems
        run_dir = root / f"sft_{arm.lower()}"
        share_assets(base, run_dir)
        options = sft_arguments(config, common, development)
        run_module(run_dir, run_dir / "train.log", "scripts.chat_sft", *options, "--model-step", config.base_steps)
        metadata = verify_completed(run_dir, "sft", config.sft_steps, config.vocab_size)
        weights, _, _ = load_state(run_dir, config.sft_steps)
        changed = sum(torch.count_nonzero(weights[key] != value).item() for key, value in base_weights.items())
        events = updates(sft_dir(run_dir), metadata)
        require_finite(events, f"SFT {arm} updates")
        if len(events) != config.sft_steps or not changed:
            raise ValueError(f"SFT {arm} did not complete all effective updates")
        for event in events:
            seen = {region for region in ("plan", "reasoning", "verification", "answer")
                    if event["region_target_counts"].get(region, 0)}
            if seen != CONTENT_REGIONS[arm] or event["valid_targets"] <= 0:
                raise ValueError(f"SFT {arm} has incorrect region exposure")
        rank = metadata["sft_resume"]["rank_states"][0]
        manifest["arms"][arm] = {
            "checkpoint_id": metadata["checkpoint_id"], "base_checkpoint_id": base_metadata["checkpoint_id"],
            "questions": len(rows), "exposure": rank["committed_counts"],
            "supervision_by_question": rank["committed_item_targets"], "packer": rank["packer"],
            "input_slots": metadata["sft_resume"].get("processed_input_tokens"),
            "supervised_tokens": sum(event["valid_targets"] for event in events),
            "estimated_update_flops": flops_per_token * sum(event["nominal_tokens"] for event in events),
            "parameter_change_count": changed,
            "parameter_change_fraction": changed / sum(value.numel() for value in base_weights.values()),
            "updates": events, **training_stats(run_dir / "train.log"),
        }
        _write_json_atomic(root / "run_manifest.json", manifest)
    manifest["matched_exposure"] = check_exposure(list(manifest["arms"].values()))

    # Preserve the exact two-update LR horizon. Fork C at its committed step 1.
    continuous = root / "sft_c"
    resumed = root / "sft_c_resumed"
    share_assets(base, resumed)
    source, destination = sft_dir(continuous), sft_dir(resumed)
    _, _, resume_origin, _ = load_checkpoint_with_tokenizer(source, 1, "cpu", load_optimizer=True)
    names = ["meta_000001.json", "model_000001.pt",
             *(f"optim_000001_rank{rank}.pt" for rank in resume_origin["optimizer_ranks"]),
             f"tokenizers/{resume_origin['tokenizer']['sha256']}.json"]
    for name in names:
        artifact = destination / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, artifact)
    options = sft_arguments(config, common, cohort / "C" / "development")
    run_module(resumed, resumed / "train.log", "scripts.chat_sft", *options, "--resume-step", 1)
    resumed_meta = verify_completed(resumed, "sft", config.sft_steps, config.vocab_size)
    assert_equal_states(load_state(continuous, config.sft_steps), load_state(resumed, config.sft_steps))
    last = updates(sft_dir(resumed), resumed_meta)[-1]
    expected = manifest["arms"]["C"]["updates"][-1]
    for key in ("loss_nats_sum", "learning_rates", "region_ce", "region_target_counts"):
        if last[key] != expected[key]:
            raise ValueError(f"resumed SFT changes {key}")
    manifest["resume"] = {"arm": "C", "from_step": 1, "to_step": config.sft_steps,
                          "source_checkpoint_id": resume_origin["checkpoint_id"],
                          "source_tokenizer_sha256": resume_origin["tokenizer"]["sha256"],
                          "exact_parameters_optimizer_rng_packer_exposure_and_loss": True}

    evaluations = root / "evaluations"
    evaluations.mkdir()
    manifest["evaluations"] = {}
    for arm in ARMS:
        reports = {}
        for split, bundle in (("seen", "development"), ("dev", "development"), ("test", "sealed_test")):
            directory = cohort / arm / bundle
            corpus_manifest = load_manifest(directory)
            if corpus_manifest["publication_id"] != load_manifest(cohort / arm / "development")["publication_id"]:
                raise ValueError("sealed arithmetic publication differs from the development identity")
            output = evaluations / f"{arm.lower()}-{split}.json"
            run_module(root / f"sft_{arm.lower()}", evaluations / f"{arm.lower()}-{split}.log", "eval.reasoning_eval",
                       "--split", split, "--corpus-dir", directory, "--corpus-manifest-sha256",
                       sha256_file(directory / "manifest.json"), "--source", "sft", "--model-tag", MODEL_TAG,
                       "--step", config.sft_steps, "--output", output, "--attention-backend", "sdpa",
                       "--device-type", config.device, "--compute-dtype", config.compute_dtype,
                       "--tools", "off", "--temperature", 0, "--top-k", 0, "--seed", config.seed,
                       "--max-new-tokens", config.max_new_tokens)
            report = json.loads(output.read_text(encoding="utf-8"))
            reports[split] = report["arithmetic"]
        manifest["evaluations"][arm] = reports
        _write_json_atomic(root / "run_manifest.json", manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--pretrain-data", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    train_smoke(read_config(args.config), args.input_dir.resolve(), args.pretrain_data.resolve(), args.run_dir.resolve())


if __name__ == "__main__":
    main()
