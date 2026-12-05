"""Clean dialogue into text JSONL for BASE Parquet preparation."""

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import regex
from opencc import OpenCC

from data.base.dialogue_profile import DialogueProfile
from data.dialogue_formats import adapt_record
from data.dialogue_quality import DialogueDiagnostics, load_human_verdicts
from data.raw_records import (
    JSON_WRAPPERS,
    STRUCTURED_SUFFIXES,
    decode_csv_fields,
    iter_json_rows,
    iter_table_rows,
    open_jsonl,
    unique_json_wrapper,
)
from nanochat.data_quality.article_lineage import article_keys, record_metadata
from nanochat.data_quality.text_cleaning import normalize_nfc_whitespace_key, normalize_pretrain_text
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.fingerprints import canonical_json_sha256, sha256_file, strict_json_loads
from nanochat.report_artifacts import atomic_write_json

RULE_VERSION = "nanochat.base_dialogue.v3"
MIN_COMPLETE_TURNS = 1
TURN_MODES = ("any", "single_turn", "multi_turn")
ROLE_LABELS = {"system": "系统", "user": "用户", "assistant": "助手"}
HAN = regex.compile(r"\p{Script=Han}")
KANA = regex.compile(r"[\p{Script=Hiragana}\p{Script=Katakana}]")
HANGUL = regex.compile(r"\p{Script=Hangul}")
REPETITION = re.compile(r"(.)(?:\1){19,}")
CODE_SPANS = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`")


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
                    fields = ["messages", "conversations", "conversation", "metadata", "source_group_ids", "parent_document_ids"]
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
                None if {"messages", "conversation", "instruction", "prompt"} & row.keys()
                else unique_json_wrapper(row, source=path)
            ),
        )
        for index, raw in enumerate(rows, 1):
            yield {"file": str(path), "record": index}, canonical_json_sha256(raw), raw, None


def adapt_dialogue(raw, source_format):
    if source_format == "auto" and isinstance(raw, dict):
        if "messages" not in raw:
            if "conversation" in raw:
                source_format = "wildchat"
            elif "prompt" in raw and "message_tree_id" in raw:
                source_format = "oasst"
            elif "instruction" in raw:
                source_format = "belle"
    try:
        raw = adapt_record(raw, source_format)
    except ValueError:
        raise ValueError("invalid_source_format") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("messages"), list):
        raise ValueError("invalid_structure")
    return raw["messages"]


def text_rejections(content, simplified):
    findings = scan_text_safety(content)
    if any(item.severity in BLOCKING_SEVERITIES and item.category not in BLOCKING_CATEGORIES for item in findings):
        yield "high_risk_text"
    if any(item.category in BLOCKING_CATEGORIES for item in findings):
        yield "personal_information"
    prose = CODE_SPANS.sub(" ", content)
    if simplified.convert(prose) != prose:
        yield "traditional_or_mixed_chinese"
    if KANA.search(prose):
        yield "japanese_kana"
    if HANGUL.search(prose) and not HAN.search(prose):
        yield "hangul_without_han"


def normalize_messages(raw_messages, simplified, *, ignored_rules=(), observed=None):
    messages = []
    for index, message in enumerate(raw_messages):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("invalid_message")
        role = message.get("role")
        if role not in ("user", "assistant") and not (index == 0 and role == "system"):
            raise ValueError("invalid_role_order")
        try:
            content = normalize_pretrain_text(message["content"])
        except ValueError:
            raise ValueError("invalid_text") from None
        for reason in text_rejections(content, simplified):
            if observed is not None:
                observed.add(reason)
            if reason not in ignored_rules:
                raise ValueError(reason)
        messages.append((role, content))
    return messages


def clean_dialogue(raw, source_format, *, simplified, review_message_chars=4096):
    messages = normalize_messages(adapt_dialogue(raw, source_format), simplified)
    return render_dialogue(messages, review_message_chars)


def structure_rejections(blocks, min_complete_turns, require_han):
    if blocks and blocks[0][0] != "user":
        yield "invalid_role_order"
    if len(blocks) < 2 * min_complete_turns or len(blocks) % 2:
        yield "incomplete_multi_turn"
    if require_han and not any(HAN.search(CODE_SPANS.sub(" ", text)) for _, block in blocks for text in block):
        yield "no_chinese_text"


def render_dialogue(
    messages, review_message_chars, *, min_complete_turns=MIN_COMPLETE_TURNS, require_han=True, observed=None,
):
    # Count adjacent messages of the same role as one block for validation.
    # Rendering still emits each original message separately.
    blocks = [
        (role, tuple(text for _, text in block))
        for role, block in groupby(messages, key=lambda message: message[0])
        if role != "system"
    ]
    failures = structure_rejections(blocks, min_complete_turns, require_han)
    first_failure = next(failures, None)
    if first_failure is not None:
        if observed is not None:
            observed.add(first_failure)
            observed.update(failures)
        raise ValueError(first_failure)

    turns = [(question, answer) for (_, question), (_, answer) in zip(blocks[::2], blocks[1::2])]
    turn_keys = [
        tuple(normalize_nfc_whitespace_key("\n".join(block)) for block in turn)
        for turn in turns
    ]
    flags = []
    if len(set(turn_keys)) < len(turn_keys):
        flags.append("repeated_turn")
    if any(question == answer for question, answer in turn_keys):
        flags.append("echoed_question")
    if any(REPETITION.search(content) for _, content in messages):
        flags.append("repeated_characters")
    if any(HANGUL.search(content) for _, content in messages):
        flags.append("contains_hangul")
    max_message_chars = max(len(content) for _, content in messages)
    if max_message_chars > review_message_chars:
        flags.append("long_message")

    text = "\n\n".join(f"{ROLE_LABELS[role]}：\n{content}" for role, content in messages)
    first_prompt = turn_keys[0][0]
    group_prompt = first_prompt.rstrip(" 。！!？?") or first_prompt
    return text, group_prompt, len(turns), max_message_chars, flags


def normalized_dialogue_key(messages):
    # Keep multiline code, indentation, and markup significant.
    return canonical_json_sha256([
        (role, content if any(marker in content for marker in ("\n", "\t", "`", "$", "<"))
         or content.startswith(" ") else normalize_nfc_whitespace_key(content))
        for role, content in messages
    ])


def write_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(inputs, output, *, source_format, val_inputs, seed=42, review_message_chars=4096,
            tokenizer=None, training_window=None, semantic_audit=None, human_semantic_audit=None,
            turn_mode="any"):
    if turn_mode not in TURN_MODES:
        raise ValueError(f"unknown turn mode: {turn_mode}")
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
    retained_turns = {"train": Counter(), "val": Counter()}
    pending_human, human_identity = load_human_verdicts(human_semantic_audit)
    human_verdicts = dict(pending_human)
    review_flags = Counter()
    simplified = OpenCC("t2s.json")
    input_hashes = ["sha256:" + sha256_file(path) for path in inputs + val_inputs]
    before = DialogueProfile(tokenizer, training_window)
    after = DialogueProfile(tokenizer, training_window)
    with TemporaryDirectory(prefix=".base-dialogue-", dir=output.parent) as workspace:
        stage = Path(workspace) / "published"
        stage.mkdir()
        source_placements = {}
        with closing(sqlite3.connect(Path(workspace) / "dialogue.sqlite")) as database:
            diagnostics = DialogueDiagnostics(database)
            database.execute(
                "CREATE TABLE documents (digest TEXT PRIMARY KEY, normalized TEXT UNIQUE, "
                "group_id TEXT, split TEXT, row TEXT)"
            )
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
                                metadata = record_metadata(raw, source=location) if isinstance(raw, dict) else {}
                                raw_messages = adapt_dialogue(raw, source_format)
                                before.add(raw_messages)
                                messages = normalize_messages(raw_messages, simplified)
                                text, first_prompt, turns, max_message_chars, flags = render_dialogue(
                                    messages, review_message_chars,
                                )
                            except ValueError as exc:
                                reason = str(exc)
                            else:
                                for key in article_keys(metadata, source=location):
                                    previous_split, previous_source = source_placements.setdefault(key, (split, location))
                                    if previous_split != split:
                                        raise ValueError(f"article overlaps train and validation: {previous_source} and {location}")
                                digest = canonical_json_sha256(text)
                                normalized = normalized_dialogue_key(messages)
                                group = canonical_json_sha256([seed, first_prompt])
                                if (
                                    training_window is not None
                                    and len(tokenizer.encode_ordinary(text)) > training_window
                                ):
                                    flags.append("over_training_window")
                                row = {
                                    **provenance, "text": text, "dialogue_id": digest,
                                    "group_id": group, "turns": turns, "chars": len(text),
                                    "max_message_chars": max_message_chars,
                                    "review_flags": flags,
                                    **({"metadata": metadata} if metadata else {}),
                                }
                                human_checks = human_verdicts.get(digest, {})
                                pending_human.pop(digest, None)
                                if "flag" in human_checks.values():
                                    counts["human_semantic_flag"] += 1
                                    write_row(rejected, {
                                        **provenance, "split": split, "dialogue_id": digest,
                                        "reason": "human_semantic_flag", "semantic_checks": human_checks,
                                    })
                                    continue
                                inserted = database.execute(
                                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                                    (digest, normalized, group, split, json.dumps(row, ensure_ascii=False)),
                                )
                                if inserted.rowcount:
                                    normalized_messages = [
                                        {"role": role, "content": content} for role, content in messages
                                    ]
                                    diagnostics.add(split, location, normalized_messages)
                                    if turn_mode in ("any", "single_turn" if turns == 1 else "multi_turn"):
                                        review_flags.update(flags)
                                        after.add(normalized_messages, text=text)
                                else:
                                    representative, existing_split = database.execute(
                                        "SELECT digest, split FROM documents WHERE digest = ? OR normalized = ?",
                                        (digest, normalized),
                                    ).fetchone()
                                    if existing_split != split:
                                        raise ValueError(f"{location}: duplicate dialogue across train and validation")
                                    reason = "duplicate" if representative == digest else "normalized_duplicate"
                        if reason is not None:
                            counts[reason] += 1
                            write_row(rejected, {
                                **provenance, "reason": reason, "rule_version": RULE_VERSION,
                                "representative_dialogue_id": representative,
                            })

            if pending_human:
                raise ValueError(f"human semantic audit has {len(pending_human)} unmatched dialogue IDs")
            quality_diagnostics = diagnostics.report()
            with ExitStack() as stack:
                review = stack.enter_context((stage / "review.jsonl").open("w", encoding="utf-8"))
                rejected = stack.enter_context((stage / "rejected.jsonl").open("a", encoding="utf-8"))
                outputs = {
                    split: stack.enter_context((stage / f"{split}.jsonl").open("w", encoding="utf-8"))
                    for split in ("train", "val")
                }
                for row, split, semantic_checks in database.execute(
                    "SELECT row, split, checks "
                    "FROM documents LEFT JOIN semantic_review USING (digest) ORDER BY documents.rowid"
                ):
                    document = json.loads(row)
                    turns = document["turns"]
                    if turn_mode not in ("any", "single_turn" if turns == 1 else "multi_turn"):
                        counts["turn_mode_mismatch"] += 1
                        write_row(rejected, {
                            "source": document["source"], "source_sha256": document["source_sha256"],
                            "split": split, "turns": turns, "reason": "turn_mode_mismatch",
                            "rule_version": RULE_VERSION,
                        })
                        continue
                    outputs[split].write(row + "\n")
                    counts[split] += 1
                    retained_turns[split][turns] += 1
                    checks = json.loads(semantic_checks) if semantic_checks is not None else {}
                    checks.update(human_verdicts.get(document["dialogue_id"], {}))
                    if checks:
                        counts["semantic_audited"] += 1
                    if document["review_flags"] or any(result != "pass" for result in checks.values()):
                        counts["review"] += 1
                        document.pop("text")
                        write_row(review, {**document, "split": split, "rule_version": RULE_VERSION,
                                           "semantic_checks": checks})

            leak_counts = {}
            for key in ("digest", "normalized", "group_id"):
                leak_counts[key] = database.execute(
                    f"SELECT COUNT(*) FROM (SELECT {key} FROM documents GROUP BY {key} "
                    "HAVING MIN(split) "
                    "< MAX(split))"
                ).fetchone()[0]
            if any(leak_counts.values()):
                raise RuntimeError("BASE dialogue split leakage detected")

        if not counts["train"] or not counts["val"]:
            raise ValueError("train and validation must both contain valid dialogues")
        report = {
            "schema": RULE_VERSION,
            "inputs": [str(path) for path in inputs + val_inputs],
            "input_sha256": input_hashes,
            "source_format": source_format,
            "turn_mode": turn_mode,
            "retained_turn_distribution": {
                split: {str(turns): count for turns, count in sorted(distribution.items())}
                for split, distribution in retained_turns.items()
            },
            "language_policy": "han_required_opencc_t2s_unchanged_no_kana",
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
        if human_identity is not None:
            report["human_semantic_audit"] = human_identity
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
            "near_duplicates_checked": True,
            "near_duplicate_diagnostics": quality_diagnostics["cross_split_near_duplicates"],
        }, pretty=True)
        atomic_write_json(stage / "dialogue_quality_report.json", quality_diagnostics, pretty=True)
        stage.rename(output)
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
            "training_window": (int,), "turn_mode": (str,),
        }
        for key, value in defaults.items():
            if key not in expected_types or type(value) not in expected_types[key]:
                config_parser.error(f"unsupported or invalid config option: {key}")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON defaults, overridden by explicit CLI options")
    parser.add_argument("--val-input", type=Path, action="append", required=True)
    parser.add_argument("--train-input", type=Path, action="append", required=True, help="JSON, JSONL, JSONL.GZ or Parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-format", choices=("auto", "lccc", "belle", "wildchat", "oasst"), default="auto")
    parser.add_argument("--turn-mode", choices=TURN_MODES, default="any")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-message-chars", type=int, default=4096)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--training-window", type=int)
    parser.add_argument("--semantic-audit", type=Path, help="offline dialogue verdicts in JSONL")
    parser.add_argument("--human-semantic-audit", type=Path, help="human verdicts; flagged dialogues are excluded")
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.turn_mode not in TURN_MODES:
        parser.error("--turn-mode must be any, single_turn or multi_turn")
    if args.review_message_chars <= 0:
        parser.error("--review-message-chars must be positive")
    if args.training_window is not None and (args.training_window <= 0 or not args.tokenizer_dir):
        parser.error("--training-window requires a positive value and --tokenizer-dir")
    tokenizer = None
    if args.tokenizer_dir:
        from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

        tokenizer, _ = load_tokenizer_from_dir(args.tokenizer_dir)
    inputs = [path.resolve() for path in args.train_input]
    for path in inputs + args.val_input:
        if not path.is_file() or not path.name.lower().endswith(STRUCTURED_SUFFIXES):
            parser.error(f"expected an existing JSON, JSONL, JSONL.GZ, CSV or Parquet file: {path}")
    if args.semantic_audit and args.semantic_audit.suffix != ".jsonl":
        parser.error("--semantic-audit requires a JSONL file")
    report = prepare(
        inputs, args.output_dir.absolute(), source_format=args.source_format,
        val_inputs=args.val_input, seed=args.seed, review_message_chars=args.review_message_chars,
        tokenizer=tokenizer, training_window=args.training_window,
        semantic_audit=args.semantic_audit,
        human_semantic_audit=args.human_semantic_audit,
        turn_mode=args.turn_mode,
    )
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
