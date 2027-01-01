"""Verify local data and checkpoint identities for the MiniMind training profiles."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from data.parquet.quality import sha256_file
from scripts.fetch_training_corpora import PINS, resolve_minimind_training_sources


def bind_workflow(work, profile, tag, checkpoints, *, resume=False, architecture="plain"):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", tag):
        raise ValueError("invalid MiniMind model tag")
    path = work / "workflow.json"
    if path.is_symlink():
        raise ValueError("unexpected MiniMind workflow manifest link")
    requested = {"version": 1, "profile": profile, "tag": tag, "checkpoints": str(checkpoints.resolve())}
    if architecture != "plain":
        requested["architecture"] = architecture
    if path.exists():
        if json.loads(path.read_bytes()) != requested:
            raise ValueError("MiniMind work directory belongs to a different profile, architecture or checkpoint root")
        if not resume:
            raise ValueError("MiniMind workflow already exists; use --resume or a new work directory")
    else:
        if resume:
            raise ValueError("MiniMind work directory has no recorded workflow to resume")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(requested, stream, indent=2)
            stream.write("\n")


def _prepared_shards(output):
    from nanochat.dataset import get_parquet_paths

    test_dir = output / "test"
    if test_dir.exists() or test_dir.is_symlink():
        raise ValueError(f"Unexpected Test split in prepared MiniMind artifact: {output}")
    shards = [Path(filename) for split in ("train", "val") for filename in get_parquet_paths(split, output)]
    if (set(output.rglob("*.parquet")) != set(shards)
            or any(shard.resolve() != shard for shard in shards)):
        raise ValueError(f"Prepared MiniMind artifact has unexpected or indirect Parquet files: {output}")
    return shards


def _read_coverage(output):
    path = output / "coverage.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular MiniMind coverage report: {path}")
    return path.read_bytes()


def _check_snapshot(output, coverage, binding, *, create=False):
    if binding is not None:
        digest = hashlib.sha256(coverage).hexdigest()
        if binding.is_symlink():
            raise ValueError("unexpected MiniMind artifact binding link")
        if create and not binding.exists():
            with binding.open("x", encoding="utf-8") as stream:
                stream.write(digest + "\n")
        elif not binding.is_file() or binding.read_text(encoding="utf-8").strip() != digest:
            raise ValueError(f"Prepared MiniMind artifact differs from the workflow snapshot: {output}")


def _verified_parquet(output, coverage, *, binding=None):
    from nanochat.dataset_isolation import checked_sha256, shard_stat

    shards = _prepared_shards(output)
    _check_snapshot(output, coverage, binding)
    evidence = {shard: checked_sha256(shard) for shard in shards}
    actual = {shard.relative_to(output).as_posix(): evidence[shard][0] for shard in shards}
    if actual != json.loads(coverage).get("files"):
        raise ValueError(f"Prepared MiniMind artifact has different Parquet contents or splits: {output}")
    if (_prepared_shards(output) != shards or any(shard_stat(shard) != state for shard, (_, state) in evidence.items())
            or _read_coverage(output) != coverage):
        raise ValueError(f"Prepared MiniMind artifact changed during verification: {output}")
    _check_snapshot(output, coverage, binding)
    return actual


def verified_prepared(output, source, tokenizer_dir=None, *, context=768,
                      seed=42, dev_permyriad=100, max_dev_rows=2048, binding=None, require_existing_binding=False):
    from nanochat.agent.protocol import TOOL_ACTION_FORMAT
    from nanochat.chat_protocol import chat_protocol_record
    from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
    from scripts.prepare_minimind import converter_sha256

    output = output.resolve()
    coverage = _read_coverage(output)
    report = json.loads(coverage)
    expected = {"source": source, "source_sha256": PINS[source], "seed": seed,
                "dev_permyriad": dev_permyriad, "converter_sha256": converter_sha256(),
                "context": None, "max_dev_rows": None}
    if tokenizer_dir is not None:
        tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
        expected.update(context=context, max_dev_rows=max_dev_rows, tokenizer_sha256=tokenizer_sha256(tokenizer),
                        chat_protocol=chat_protocol_record(), vocab_size=tokenizer.get_vocab_size(),
                        tool_action_format=TOOL_ACTION_FORMAT)
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Prepared MiniMind artifact has different source or conversion settings: {output}")
    if require_existing_binding and binding is None:
        raise ValueError("Expected the pretraining coverage binding")
    _verified_parquet(output, coverage, binding=binding if require_existing_binding else None)
    if not require_existing_binding:
        _check_snapshot(output, coverage, binding, create=True)
    return report


def sft_dataset_name(work, checkpoint_dir):
    """Keep a committed SFT stage on the dataset recorded in its checkpoint."""
    from nanochat.checkpoint_manager import _read_metadata, find_last_step

    label = checkpoint_dir / "labels.json"
    if checkpoint_dir.is_symlink() or label.is_symlink():
        raise ValueError("Unexpected MiniMind SFT checkpoint link")
    final = json.loads(label.read_bytes()).get("final") if label.is_file() else None
    step = final["step"] if final is not None else find_last_step(checkpoint_dir, purpose="resume")
    if type(step) is not int or step < 0:
        raise ValueError("Invalid MiniMind SFT checkpoint step")
    config = _read_metadata(checkpoint_dir, step)["user_config"]
    saved = config.get("sft_dataset_path")
    if isinstance(saved, str):
        path = Path(saved).resolve()
        for name in ("sft", "sft-isolated"):
            if path == (work / name).resolve():
                return name
    raise ValueError(f"MiniMind SFT checkpoint uses a dataset outside this workflow: {checkpoint_dir}")


def final_checkpoint(root, stage, tag, tokenizer_dir, *, parent_id=None, data_dir=None, binding=None):
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    from nanochat.checkpoint_selection import resolve_checkpoint
    from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256

    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", tag):
        raise ValueError("invalid MiniMind model tag")
    family = root / CHECKPOINT_FAMILIES[stage]
    directory = family / tag
    label = directory / "labels.json"
    if label.is_symlink():
        raise ValueError("unexpected MiniMind checkpoint label link")
    if not label.is_file() or "final" not in json.loads(label.read_bytes()):
        return None
    if stage == "base" and (data_dir is None or binding is None):
        raise ValueError("Base final verification requires prepared data and the pretraining coverage binding")
    tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
    checkpoint = resolve_checkpoint(family, source=stage, purpose="evaluate", model_tag=tag,
                                    tokenizer_sha256=tokenizer_sha256(tokenizer))
    if parent_id is not None and checkpoint.metadata.get("sft_parent_id") != parent_id:
        raise ValueError(f"Final MiniMind checkpoint belongs to a different parent: {directory}")
    if data_dir is not None:
        data_dir = data_dir.resolve()
        data_key = "dataset_path" if stage == "base" else "sft_dataset_path"
        saved_path = checkpoint.metadata["user_config"].get(data_key)
        if stage == "base" and isinstance(saved_path, list) and len(saved_path) == 1:
            saved_path = saved_path[0]
        if not isinstance(saved_path, str) or Path(saved_path).resolve() != data_dir:
            raise ValueError(f"Final MiniMind checkpoint uses a different dataset: {directory}")
        if stage == "base":
            expected = _verified_parquet(data_dir, _read_coverage(data_dir), binding=binding)
            shards = checkpoint.metadata["training_data_identity"]["shards"]
            recorded = {Path(shard["path"]).relative_to(data_dir).as_posix(): shard["sha256"]
                        for shard in shards}
            if len(recorded) != len(shards) or recorded != expected:
                raise ValueError(f"Final MiniMind Base checkpoint uses different Parquet shards: {directory}")
        elif stage == "sft":
            from nanochat.dataset_isolation import fingerprint_sft_files

            if binding is not None:
                _check_snapshot(data_dir, _read_coverage(data_dir), binding)
            paths = [*_prepared_shards(data_dir), data_dir / "coverage.json"]
            recorded = (checkpoint.metadata.get("sft_resume") or {}).get("data_fingerprint")
            if recorded != fingerprint_sft_files(data_dir, paths):
                raise ValueError(f"Final MiniMind SFT checkpoint uses different prepared data: {directory}")
    return checkpoint


def verified_evaluation(output, profile, checkpoint_id, step, tokenizer_sha, *, dialogue=None):
    """Reuse a comparison only for the exact workflow protocol and model identity."""
    from scripts import minimind_eval as evaluator

    if output.is_symlink() or not output.is_file():
        raise ValueError(f"Expected a regular MiniMind evaluation report: {output}")
    report = json.loads(output.read_bytes())
    expected = {
        "evaluation_protocol": evaluator.EVALUATION_PROTOCOL,
        "evaluation_code_sha256": sha256_file(Path(evaluator.__file__)),
        "evaluation_mode": "dialogue" if dialogue else "benchmark",
        "evaluation_precision": "float32", "nanochat_checkpoint": checkpoint_id, "nanochat_step": step,
        "nanochat_tokenizer_sha256": tokenizer_sha, "baseline_profile": profile,
        "baseline_revision": evaluator.ZERO_REVISION if profile == "zero" else evaluator.BASELINE_REVISION,
        "baseline_weights_sha256": evaluator.ZERO_SHA256 if profile == "zero" else evaluator.BASELINE_FILES["model.safetensors"],
        "baseline_tokenizer_sha256": evaluator.BASELINE_FILES["tokenizer.json"],
        "baseline_template_sha256": evaluator.BASELINE_FILES["chat_template.jinja"],
    }
    if dialogue:
        expected.update(dialogue_sha256=sha256_file(dialogue), output_tokens=128, tools_enabled=False)
    else:
        expected.update(tasks=list(evaluator.TASKS), limit=None, num_fewshot=0, default_generation_output_tokens=128)
    error = f"MiniMind evaluation report does not match this checkpoint and evaluation request: {output}"
    if not isinstance(report, dict) or any(key not in report or report[key] != value for key, value in expected.items()):
        raise ValueError(error)
    result_fields = {"cases": list, "finishes": dict} if dialogue else {"nanochat": dict, "minimind": dict}
    if any(not isinstance(report.get(key), kind) or not report[key] for key, kind in result_fields.items()):
        raise ValueError(error)
    if not dialogue:
        samples = report.get("sample_fingerprints")
        paired = report.get("paired_accuracy")
        if (not isinstance(samples, dict) or not isinstance(paired, dict) or not samples
                or samples.keys() != paired.keys() or report["nanochat"].keys() != report["minimind"].keys()
                or not samples.keys() <= report["nanochat"].keys()
                or any(not any(name == task or name.startswith(f"{task}_") for name in samples)
                       for task in evaluator.TASKS)):
            raise ValueError(error)
        for name, fingerprint in samples.items():
            if (not isinstance(fingerprint, dict) or type(fingerprint.get("rows")) is not int
                    or fingerprint["rows"] < 1 or not isinstance(paired[name], dict)
                    or not isinstance(paired[name].get("acc"), dict)
                    or paired[name]["acc"].get("n") != fingerprint["rows"]):
                raise ValueError(error)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    sources = subparsers.add_parser("sources")
    sources.add_argument("root", type=Path)
    sources.add_argument("profile", choices=("zero", "full"))
    sources.add_argument("--rlaif", action="store_true")
    workflow = subparsers.add_parser("bind")
    workflow.add_argument("work", type=Path)
    workflow.add_argument("profile", choices=("zero", "full"))
    workflow.add_argument("tag")
    workflow.add_argument("checkpoints", type=Path)
    workflow.add_argument("--resume", action="store_true")
    prepared = subparsers.add_parser("verify-prepared")
    prepared.add_argument("output", type=Path)
    prepared.add_argument("source", choices=tuple(PINS))
    prepared.add_argument("--tokenizer-dir", type=Path)
    prepared.add_argument("--binding", type=Path)
    prepared.add_argument("--require-existing-binding", action="store_true")
    isolation = subparsers.add_parser("isolate-sft")
    isolation.add_argument("work", type=Path)
    sft_data = subparsers.add_parser("sft-dataset")
    sft_data.add_argument("work", type=Path)
    sft_data.add_argument("checkpoints", type=Path)
    rlaif = subparsers.add_parser("verify-rlaif")
    rlaif.add_argument("output", type=Path)
    rlaif.add_argument("--protect-sft-val", type=Path)
    rlaif.add_argument("--protect-questions", type=Path)
    evaluation = subparsers.add_parser("verify-evaluation")
    evaluation.add_argument("output", type=Path)
    evaluation.add_argument("profile", choices=("zero", "full"))
    evaluation.add_argument("checkpoint_id")
    evaluation.add_argument("step", type=int)
    evaluation.add_argument("--tokenizer-dir", type=Path, required=True)
    evaluation.add_argument("--dialogue", type=Path)
    final = subparsers.add_parser("final")
    final.add_argument("checkpoints", type=Path)
    final.add_argument("stage", choices=("base", "sft"))
    final.add_argument("tag")
    final.add_argument("tokenizer", type=Path)
    final.add_argument("--parent-id")
    final.add_argument("--data-dir", type=Path)
    final.add_argument("--binding", type=Path)
    args = parser.parse_args()
    if args.command == "sources":
        profile = "minimind-mini" if args.profile == "zero" else "minimind-full"
        paths = resolve_minimind_training_sources(args.root, profile, include_rlaif=args.rlaif)
        print(paths["base"])
        print(paths["sft"])
        if args.rlaif:
            print(paths["rlaif"])
    elif args.command == "bind":
        bind_workflow(args.work, args.profile, args.tag, args.checkpoints, resume=args.resume)
    elif args.command == "verify-prepared":
        report = verified_prepared(args.output, args.source, args.tokenizer_dir, binding=args.binding,
                                   require_existing_binding=args.require_existing_binding)
        if args.tokenizer_dir:
            print(json.dumps(report["coverage"]["train"], ensure_ascii=False))
    elif args.command == "isolate-sft":
        from scripts.minimind_isolation import isolate_sft

        report = isolate_sft(args.work)
        removed = {split: len(ids) for split, ids in report["removed_sample_ids"].items()}
        print(json.dumps({"coverage": report["coverage"]["train"], "removed": removed}, ensure_ascii=False))
    elif args.command == "sft-dataset":
        print(sft_dataset_name(args.work, args.checkpoints))
    elif args.command == "verify-rlaif":
        from scripts.prepare_downloads import verify_prepared_rlaif

        report = verify_prepared_rlaif(args.output, PINS["rlaif.jsonl"],
                                       protect_sft_val=args.protect_sft_val, protect_questions=args.protect_questions)
        print(json.dumps({"rlaif_data": report["split"], "training_ready": report["training_ready"]}))
    elif args.command == "verify-evaluation":
        from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256

        tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir)
        verified_evaluation(args.output, args.profile, args.checkpoint_id, args.step,
                            tokenizer_sha256(tokenizer), dialogue=args.dialogue)
    else:
        checkpoint = final_checkpoint(args.checkpoints, args.stage, args.tag, args.tokenizer,
                                      parent_id=args.parent_id, data_dir=args.data_dir, binding=args.binding)
        if checkpoint is not None:
            print(f"{checkpoint.step}\t{checkpoint.checkpoint_id}\t{checkpoint.directory}")


if __name__ == "__main__":
    main()
