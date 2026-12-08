"""Clean multi-turn dialogue into text JSONL for BASE Parquet preparation."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from data.base.dialogue_profile import DialogueProfile
from data.base.dialogue_cleaner import (
    LANGUAGE_POLICIES, RULE_VERSION, DialogueCleaner, DialogueDedup,
    adapt_dialogue, clean_dialogue, dialogue_group_id, language_filter_options,
)
from data.raw_records import (
    JSON_WRAPPERS,
    STRUCTURED_SUFFIXES,
    decode_csv_fields,
    iter_json_rows,
    iter_table_rows,
    open_jsonl,
    unique_json_wrapper,
)
from nanochat.data_quality.text_policy import BASE_DIALOGUE_POLICY
from nanochat.data_quality.text_validation import text_validation_identity
from nanochat.fingerprints import canonical_json_sha256, sha256_file, strict_json_loads
from nanochat.report_artifacts import atomic_write_json, publish_new_directory

DEFAULT_OUTPUT_ROOT = Path("artifacts/base_dialogue/cleaned")
SOURCE_FORMATS = ("auto", "lccc", "belle", "wildchat", "oasst", "sharegpt")


def default_output_dir(root=DEFAULT_OUTPUT_ROOT):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(root) / f"{timestamp}-{uuid4().hex[:12]}"


def iter_records(path):
    if path.suffix.lower() in (".csv", ".parquet"):
        from data.base.parquet_row_fingerprint import parquet_row_fingerprint

        for index, row in iter_table_rows(path):
            location = {"file": str(path), "record": index}
            try:
                fingerprint = parquet_row_fingerprint(row)
            except (TypeError, ValueError, RecursionError):
                yield location, None, None, "unsupported_parquet_value"
            else:
                if path.suffix.lower() == ".csv":
                    fields = ["messages", "conversations", "conversation"]
                    if "message_tree_id" in row:
                        fields.append("prompt")
                    try:
                        decode_csv_fields(row, fields, source=f"{path}:{index}")
                    except (ValueError, RecursionError):
                        yield location, fingerprint, None, "invalid_json"
                        continue
                yield location, fingerprint, row, None
        return
    if path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        with open_jsonl(path) as handle:
            for line_number, line in enumerate(handle, 1):
                location = {"file": str(path), "line": line_number}
                fingerprint = "sha256:" + hashlib.sha256(line).hexdigest()
                try:
                    raw = strict_json_loads(
                        line.removeprefix(b"\xef\xbb\xbf") if line_number == 1 else line,
                        source=location,
                    )
                except (ValueError, RecursionError):
                    yield location, fingerprint, None, "invalid_json"
                else:
                    yield location, fingerprint, raw, None
        return

    with path.open("rb") as handle:
        rows = iter_json_rows(
            handle, path, group_strings=True, wrappers=JSON_WRAPPERS,
            select_wrapper=lambda row: (
                None if {"messages", "conversations", "conversation", "instruction", "prompt"} & row.keys()
                else unique_json_wrapper(row, source=path)
            ),
        )
        for index, raw in enumerate(rows, 1):
            yield {"file": str(path), "record": index}, canonical_json_sha256(raw), raw, None


def write_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(inputs, output, *, source_format, val_inputs, seed=42, review_message_chars=4096,
            tokenizer=None, training_window=None, semantic_audit=None, language_policy="all"):
    output = Path(output).expanduser().absolute()
    ignored_rules, require_han = language_filter_options(language_policy)
    cleaning_policy = {"language_policy": language_policy, "ignore_text_rules": list(ignored_rules),
                       "require_han": require_han, "min_complete_turns": 2,
                       "exact_dedup": True, "normalized_dedup": True}
    inputs = [Path(path).resolve() for path in inputs]
    val_inputs = [Path(path).resolve() for path in val_inputs]
    if not inputs or not val_inputs:
        raise ValueError("both training and validation inputs are required")
    if set(inputs) & set(val_inputs):
        raise ValueError("training and validation input paths overlap")
    split_inputs = [(path, split) for paths, split in ((inputs, "train"), (val_inputs, "val")) for path in paths]

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    review_flags = Counter()
    cleaner = DialogueCleaner(ignored_rules=ignored_rules, require_han=require_han,
                              review_message_chars=review_message_chars, training_window=training_window,
                              count_rendered_tokens=(lambda text: len(tokenizer.encode_ordinary(text)))
                              if tokenizer is not None else None)
    input_hashes = ["sha256:" + sha256_file(path) for path in inputs + val_inputs]
    before = DialogueProfile(tokenizer, training_window, simplified=cleaner.simplified,
                             traditional=cleaner.script.to_traditional)
    after = DialogueProfile(tokenizer, training_window, simplified=cleaner.simplified,
                            traditional=before.to_traditional)
    with TemporaryDirectory(prefix=".base-dialogue-", dir=output.parent) as workspace:
        stage = Path(workspace) / "published"
        stage.mkdir()
        with closing(sqlite3.connect(Path(workspace) / "dialogue.sqlite")) as database:
            dedup = DialogueDedup(database)
            database.execute("CREATE TABLE semantic_review (digest TEXT PRIMARY KEY, checks TEXT)")
            if semantic_audit is not None:
                for _, _, item, error in iter_records(semantic_audit):
                    if error or not isinstance(item, dict) or not isinstance(item.get("dialogue_id"), str):
                        raise ValueError("invalid semantic audit entry")
                    checks = item.get("checks")
                    if not isinstance(checks, dict) or not checks or any(
                        key not in ("coherence", "relevance", "entity_consistency")
                        or value not in ("pass", "flag", "uncertain")
                        for key, value in checks.items()
                    ):
                        raise ValueError("invalid semantic audit checks")
                    database.execute(
                        "INSERT INTO semantic_review VALUES (?, ?)",
                        (item["dialogue_id"], json.dumps(checks)),
                    )
            with (stage / "rejected.jsonl").open("w", encoding="utf-8") as rejected:
                for path, split in split_inputs:
                    for location, fingerprint, raw, reason in iter_records(path):
                        counts["input"] += 1
                        provenance = {"source": location, "source_sha256": fingerprint}
                        representative = None
                        if reason is None:
                            try:
                                raw_messages = adapt_dialogue(raw, source_format)
                                before.add(raw_messages)
                                result = cleaner.clean_messages(raw_messages)
                            except ValueError as exc:
                                reason = str(exc)
                            else:
                                reason = result.reason
                            if reason is None:
                                text = result.rendered_text
                                flags = list(result.review_flags)
                                group = dialogue_group_id(seed, result.group_prompt)
                                row = {
                                    **provenance, "text": text, "dialogue_id": result.dialogue_id,
                                    "group_id": group, "turns": result.turns, "chars": len(text),
                                    "max_message_chars": result.max_message_chars, "review_flags": flags,
                                }
                                decision = dedup.add(result.dialogue_id, result.normalized_id, group, split,
                                                     json.dumps(row, ensure_ascii=False))
                                if decision.cross_split:
                                    raise ValueError(f"{location}: duplicate dialogue across train and validation")
                                reason = decision.reason
                                representative = decision.representative
                                if reason is None:
                                    review_flags.update(flags)
                                    after.add([{"role": role, "content": content} for role, content in result.messages],
                                              text=text, rendered_tokens=result.rendered_tokens)
                        if reason is not None:
                            counts[reason] += 1
                            write_row(rejected, {
                                **provenance, "reason": reason, "rule_version": RULE_VERSION,
                                "representative_dialogue_id": representative,
                            })

            with ExitStack() as stack:
                review = stack.enter_context((stage / "review.jsonl").open("w", encoding="utf-8"))
                outputs = {
                    split: stack.enter_context((stage / f"{split}.jsonl").open("w", encoding="utf-8"))
                    for split in ("train", "val")
                }
                for row, split, semantic_checks in database.execute(
                    "SELECT row, split, checks "
                    "FROM documents LEFT JOIN semantic_review USING (digest) ORDER BY documents.rowid"
                ):
                    outputs[split].write(row + "\n")
                    counts[split] += 1
                    document = json.loads(row)
                    checks = json.loads(semantic_checks) if semantic_checks is not None else {}
                    if checks:
                        counts["semantic_audited"] += 1
                    if document["review_flags"] or any(result != "pass" for result in checks.values()):
                        counts["review"] += 1
                        document.pop("text")
                        write_row(review, {**document, "split": split, "rule_version": RULE_VERSION,
                                           "semantic_checks": checks})

            leak_counts = dedup.leak_counts()
            if any(leak_counts.values()):
                raise RuntimeError("BASE dialogue split leakage detected")

        if not counts["train"] or not counts["val"]:
            raise ValueError("train and validation must both contain valid dialogues")
        report = {
            "schema": RULE_VERSION,
            "inputs": [str(path) for path in inputs + val_inputs],
            "input_sha256": input_hashes,
            "output_dir": str(output),
            "source_format": source_format,
            "language_policy": language_policy,
            "cleaning_policy": cleaning_policy,
            "cleaning_policy_sha256": canonical_json_sha256(cleaning_policy),
            "text_validation": text_validation_identity(replace(BASE_DIALOGUE_POLICY, strict_chinese=require_han)),
            "review_message_chars": review_message_chars,
            "counts": dict(counts),
            "review_flags": dict(review_flags),
            "split": {"method": "explicit", "validation_inputs": [str(path) for path in val_inputs]},
        }
        if input_hashes != ["sha256:" + sha256_file(path) for path in inputs + val_inputs]:
            raise ValueError("cleaning inputs changed while processing")
        if tokenizer is not None:
            report["tokenizer_fingerprint"] = getattr(tokenizer, "semantic_fingerprint", None)
            report["token_counts"] = {"raw_body": sum(before.language_tokens.values()),
                                      "retained_rendered": sum(length * count for length, count in after.lengths.items())}
        atomic_write_json(stage / "cleaning_report.json", report, pretty=True)
        atomic_write_json(stage / "language_distribution.json", {
            "before": before.report(), "after": after.report(),
            "token_scope": {"before": "message_contents", "after": "rendered_document"},
        }, pretty=True)
        atomic_write_json(stage / "duplicate_report.json", {
            "exact": counts["duplicate"], "normalized": counts["normalized_duplicate"],
        }, pretty=True)
        atomic_write_json(stage / "quality_distribution.json", {
            "before": dict(before.quality), "after": dict(after.quality),
            "decisions": dict(counts), "review_flags": dict(review_flags),
        }, pretty=True)
        atomic_write_json(stage / "split_leakage_report.json", {
            "cross_split_matches": leak_counts,
            "near_duplicates_checked": False,
        }, pretty=True)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output directory already exists: {output}")
        publish_new_directory(stage, output)
    return report


def main(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    config_args, _ = config_parser.parse_known_args(argv)
    defaults = {}
    if config_args.config:
        defaults = strict_json_loads(config_args.config.read_bytes(), source=config_args.config)
        if not isinstance(defaults, dict):
            config_parser.error("--config must contain a JSON object")
        expected_types = {
            "seed": (int,), "review_message_chars": (int,),
            "training_window": (int,), "language_policy": (str,),
            "source_format": (str,), "output_dir": (str,), "output_root": (str,),
        }
        for key, value in defaults.items():
            if key not in expected_types or type(value) not in expected_types[key]:
                config_parser.error(f"unsupported or invalid config option: {key}")
            if key in {"output_dir", "output_root"} and not value.strip():
                config_parser.error(f"{key} must be a non-empty path")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON defaults, overridden by explicit CLI options")
    parser.add_argument("--val-input", type=Path, action="append", required=True)
    parser.add_argument("--train-input", "--input", dest="input", type=Path, action="append", required=True, help="JSON, JSONL, JSONL.GZ or Parquet")
    parser.add_argument("--output-dir", type=Path, help="new directory for this run; defaults to a unique directory under --output-root")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help=f"parent for automatically named output directories (default: {DEFAULT_OUTPUT_ROOT})")
    parser.add_argument("--source-format", choices=SOURCE_FORMATS, default="auto")
    parser.add_argument("--language-policy", choices=LANGUAGE_POLICIES, default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-message-chars", type=int, default=4096)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--training-window", type=int)
    parser.add_argument("--semantic-audit", type=Path, help="offline dialogue verdicts in JSONL")
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.language_policy not in LANGUAGE_POLICIES:
        parser.error("invalid language_policy in configuration")
    if args.source_format not in SOURCE_FORMATS:
        parser.error("invalid source_format in configuration")
    if args.review_message_chars <= 0:
        parser.error("--review-message-chars must be positive")
    if args.training_window is not None and (args.training_window <= 0 or not args.tokenizer_dir):
        parser.error("--training-window requires a positive value and --tokenizer-dir")
    tokenizer = None
    if args.tokenizer_dir:
        from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

        tokenizer, _ = load_tokenizer_from_dir(args.tokenizer_dir)
    inputs = [path.resolve() for path in args.input]
    for path in inputs + args.val_input:
        if not path.is_file() or not path.name.lower().endswith(STRUCTURED_SUFFIXES):
            parser.error(f"expected an existing JSON, JSONL, JSONL.GZ, CSV or Parquet file: {path}")
    if args.semantic_audit and args.semantic_audit.suffix != ".jsonl":
        parser.error("--semantic-audit requires a JSONL file")
    output = args.output_dir if args.output_dir is not None else default_output_dir(args.output_root)
    report = prepare(
        inputs, output, source_format=args.source_format,
        val_inputs=args.val_input, seed=args.seed, review_message_chars=args.review_message_chars,
        tokenizer=tokenizer, training_window=args.training_window,
        semantic_audit=args.semantic_audit, language_policy=args.language_policy,
    )
    print(f"清洗结果已保存至 {report['output_dir']}", file=sys.stderr)
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
