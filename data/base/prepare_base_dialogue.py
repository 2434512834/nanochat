"""Clean multi-turn dialogue into text JSONL for BASE Parquet preparation."""

import argparse
import gzip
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

from data.dialogue_formats import adapt_record
from data.base.dialogue_profile import DialogueProfile
from nanochat.data_quality.data_safety import scan_text_safety
from nanochat.fingerprints import canonical_json_sha256, sha256_file, strict_json_loads
from nanochat.report_artifacts import atomic_write_json
from data.text_cleaning import normalize_nfc_whitespace_key, normalize_pretrain_text


RULE_VERSION = "nanochat.base_dialogue.v3"
ROLE_LABELS = {"system": "系统", "user": "用户", "assistant": "助手"}
HAN = regex.compile(r"\p{Script=Han}")
KANA = regex.compile(r"[\p{Script=Hiragana}\p{Script=Katakana}]")
HANGUL = regex.compile(r"\p{Script=Hangul}")
REPETITION = re.compile(r"(.)(?:\1){19,}")
CODE_SPANS = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`")


def iter_records(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        from data.base.parquet_row_fingerprint import parquet_row_fingerprint

        with pq.ParquetFile(path) as parquet:
            index = 0
            for batch in parquet.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    index += 1
                    location = {"file": str(path), "record": index}
                    try:
                        fingerprint = parquet_row_fingerprint(row)
                    except (TypeError, ValueError, RecursionError):
                        yield location, None, None, "unsupported_parquet_value"
                    else:
                        yield location, fingerprint, row, None
        return
    if path.name.endswith((".jsonl", ".jsonl.gz")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as handle:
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
        data = handle.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024:
        raise ValueError(f"{path}: JSON exceeds 32 MiB; export as JSONL or Parquet for streaming")
    try:
        payload = strict_json_loads(data.removeprefix(b"\xef\xbb\xbf"), source=path)
    except (ValueError, RecursionError):
        yield {"file": str(path)}, "sha256:" + hashlib.sha256(data).hexdigest(), None, "invalid_json"
        return
    rows = payload if isinstance(payload, list) else [payload]
    if rows and all(isinstance(item, str) for item in rows):
        rows = [rows]
    for index, raw in enumerate(rows, 1):
        yield {"file": str(path), "record": index}, canonical_json_sha256(raw), raw, None


def adapt_dialogue(raw, source_format):
    if isinstance(raw, list) and source_format == "auto":
        source_format = "lccc"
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
    if any(item.severity in {"high", "critical"} and item.category != "pii" for item in findings):
        yield "high_risk_text"
    if any(item.category == "pii" for item in findings):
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
        if message.get("tool_calls") or role == "tool":
            raise ValueError("unsupported_tool_dialogue")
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


def render_dialogue(messages, review_message_chars, *, min_complete_turns=2, require_han=True, observed=None):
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


def prepare(inputs, output, *, source_format, val_ratio, seed, review_message_chars=4096,
            tokenizer=None, training_window=None, semantic_audit=None):
    inputs = list(inputs)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    review_flags = Counter()
    simplified = OpenCC("t2s.json")
    input_hashes = ["sha256:" + sha256_file(path) for path in inputs]
    before = DialogueProfile(tokenizer, training_window)
    after = DialogueProfile(tokenizer, training_window)
    with TemporaryDirectory(prefix=".base-dialogue-", dir=output.parent) as workspace:
        stage = Path(workspace) / "published"
        stage.mkdir()
        with closing(sqlite3.connect(Path(workspace) / "dialogue.sqlite")) as database:
            database.execute(
                "CREATE TABLE documents (digest TEXT PRIMARY KEY, normalized TEXT UNIQUE, "
                "group_id TEXT, row TEXT)"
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
                for path in inputs:
                    for location, fingerprint, raw, reason in iter_records(path):
                        counts["input"] += 1
                        provenance = {"source": location, "source_sha256": fingerprint}
                        representative = None
                        if reason is None:
                            try:
                                raw_messages = adapt_dialogue(raw, source_format)
                                before.add(raw_messages)
                                messages = normalize_messages(raw_messages, simplified)
                                text, first_prompt, turns, max_message_chars, flags = render_dialogue(
                                    messages, review_message_chars,
                                )
                            except ValueError as exc:
                                reason = str(exc)
                            else:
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
                                }
                                inserted = database.execute(
                                    "INSERT INTO documents VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                                    (digest, normalized, group, json.dumps(row, ensure_ascii=False)),
                                )
                                if inserted.rowcount:
                                    review_flags.update(flags)
                                    after.add([{"role": role, "content": content} for role, content in messages],
                                              text=text)
                                else:
                                    representative = database.execute(
                                        "SELECT digest FROM documents WHERE digest = ? OR normalized = ?",
                                        (digest, normalized),
                                    ).fetchone()[0]
                                    reason = "duplicate" if representative == digest else "normalized_duplicate"
                        if reason is not None:
                            counts[reason] += 1
                            write_row(rejected, {
                                **provenance, "reason": reason, "rule_version": RULE_VERSION,
                                "representative_dialogue_id": representative,
                            })

            groups = database.execute("SELECT COUNT(DISTINCT group_id) FROM documents").fetchone()[0]
            if not groups or (val_ratio > 0 and groups < 2):
                raise ValueError(f"too few valid dialogue groups to split: {groups}, counts={dict(counts)}")
            val_groups = min(groups - 1, max(1, round(groups * val_ratio))) if val_ratio else 0
            database.execute(
                "CREATE TEMP TABLE validation AS SELECT DISTINCT group_id FROM documents "
                "ORDER BY group_id LIMIT ?", (val_groups,),
            )
            with ExitStack() as stack:
                review = stack.enter_context((stage / "review.jsonl").open("w", encoding="utf-8"))
                outputs = {
                    split: stack.enter_context((stage / f"{split}.jsonl").open("w", encoding="utf-8"))
                    for split in ("train", "val")
                }
                for row, is_validation, semantic_checks in database.execute(
                    "SELECT row, group_id IN (SELECT group_id FROM validation), checks "
                    "FROM documents LEFT JOIN semantic_review USING (digest) ORDER BY documents.rowid"
                ):
                    split = "val" if is_validation else "train"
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

            leak_counts = {}
            for key in ("digest", "normalized", "group_id"):
                leak_counts[key] = database.execute(
                    f"SELECT COUNT(*) FROM (SELECT {key} FROM documents GROUP BY {key} "
                    "HAVING MIN(group_id IN (SELECT group_id FROM validation)) "
                    "< MAX(group_id IN (SELECT group_id FROM validation)))"
                ).fetchone()[0]
            if any(leak_counts.values()):
                raise RuntimeError("BASE dialogue split leakage detected")

        report = {
            "schema": RULE_VERSION,
            "inputs": [str(path) for path in inputs],
            "input_sha256": input_hashes,
            "source_format": source_format,
            "language_policy": "han_required_opencc_t2s_unchanged_no_kana",
            "review_message_chars": review_message_chars,
            "counts": dict(counts),
            "review_flags": dict(review_flags),
            "split": {
                "unit": "normalized_first_user_block_without_terminal_punctuation", "seed": seed,
                "groups": groups, "validation_groups": val_groups, "requested_val_ratio": val_ratio,
            },
        }
        if input_hashes != ["sha256:" + sha256_file(path) for path in inputs]:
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
            "val_ratio": (int, float), "seed": (int,), "review_message_chars": (int,),
            "training_window": (int,),
        }
        for key, value in defaults.items():
            if key not in expected_types or type(value) not in expected_types[key]:
                config_parser.error(f"unsupported or invalid config option: {key}")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON defaults, overridden by explicit CLI options")
    parser.add_argument("--input", type=Path, action="append", required=True, help="JSON, JSONL, JSONL.GZ or Parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-format", choices=("auto", "lccc", "belle", "wildchat", "oasst"), default="auto")
    parser.add_argument("--val-ratio", type=float, default=0.01, help="fraction of dialogue groups for validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-message-chars", type=int, default=4096)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--training-window", type=int)
    parser.add_argument("--semantic-audit", type=Path, help="offline dialogue verdicts in JSONL")
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if not 0 <= args.val_ratio < 1:
        parser.error("--val-ratio must be in [0, 1)")
    if args.review_message_chars <= 0:
        parser.error("--review-message-chars must be positive")
    if args.training_window is not None and (args.training_window <= 0 or not args.tokenizer_dir):
        parser.error("--training-window requires a positive value and --tokenizer-dir")
    tokenizer = None
    if args.tokenizer_dir:
        from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

        tokenizer, _ = load_tokenizer_from_dir(args.tokenizer_dir)
    inputs = [path.resolve() for path in args.input]
    for path in inputs:
        if not path.is_file() or not path.name.endswith((".json", ".jsonl", ".jsonl.gz", ".parquet")):
            parser.error(f"expected an existing JSON, JSONL, JSONL.GZ or Parquet file: {path}")
    if args.semantic_audit and args.semantic_audit.suffix != ".jsonl":
        parser.error("--semantic-audit requires a JSONL file")
    report = prepare(
        inputs, args.output_dir.absolute(), source_format=args.source_format,
        val_ratio=args.val_ratio, seed=args.seed, review_message_chars=args.review_message_chars,
        tokenizer=tokenizer, training_window=args.training_window,
        semantic_audit=args.semantic_audit,
    )
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
