"""Profile raw BASE dialogue, with resumable read-only analysis and reports."""

import argparse
from bisect import bisect_right
from collections import Counter, OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zlib

from data.raw_records import STRUCTURED_SUFFIXES
from data.base.dialogue_language_composition import ALGORITHM_VERSION, LanguageComposition, ROLES, coverage, short_cache
from data.base.dialogue_profile_reader import iter_profile_records
from data.base.dialogue_profile_quality import STRUCTURE_HISTOGRAMS, binned_rank_correlation, language_detector
from nanochat.data_quality.text_validation import TEXT_RULE_VERSIONS, TEXT_VALIDATION_VERSION
from nanochat.fingerprints import canonical_json_sha256, file_stat_identity, sha256_file


SCHEMA = "nanochat.base_dialogue_profile.v11"
NOTICE = {
    "script_detection": "Unicode script evidence. Latin characters can be terms in text written in any language.",
    "language_identification": "Optional whole-message and paragraph predictions with confidence; no script fallback.",
    "han_style": "Directional OpenCC evidence; shared Han stays unknown. Phrase mappings can be ambiguous.",
    "composition": "Exclusive Unicode code-point categories. Emoji counts pictographic code points, not graphemes.",
    "exact": "JSONL hashes include the physical line. JSON hashes use the original item bytes and "
             "Parquet hashes use canonical row JSON.",
    "normalized": "Same NFC/whitespace key as BASE cleaning, with layout-sensitive text preserved.",
    "turns": "Adjacent user and assistant role blocks with nonempty text; invalid messages interrupt blocks.",
    "rendered_tokens": "Prospective document length with BASE role labels, separators and text normalization. "
                       "Window comparisons also include the training document's BOS token.",
    "content_tokens": "Sum of ordinary encodings of individual raw message bodies.",
    "flags": "Multiple observations can apply to a record. Feature tags are not rejection reasons.",
    "sentences": "Punctuation-delimited fragments, including a final unpunctuated fragment. "
                 "Terminal punctuation is a layout signal, not semantic completeness.",
    "repetition": "For each message and n-gram order, (positions - distinct n-grams) / positions. "
                  "Character n-grams use NFC and normalized whitespace. Token n-grams use raw body encoding.",
    "qa": "A nonempty user role block is answered when the immediately following role block "
          "has nonempty assistant text. This measures structure, not answer relevance.",
    "safety": "Message-level heuristic hits using the shared scanner. Labels are exported without evidence.",
    "rank_correlation": "Spearman correlation on binned values (length power-of-two bins and ratio deciles).",
    "threshold_simulation": "Independent message-level >= threshold scenarios; no combined rules or rows removed.",
    "corpus_signals": "Literal observations and heuristic cues. Zero-width joiners, entities, code and short "
                      "replies can be legitimate. Normalization differences compare positions, not edit distance.",
    "training_windows": "Uses rendered document lengths plus one BASE BOS. One-window excess does not "
                        "estimate packing, padding or actual data discarded.",
    "cleaning_simulation": "Optional first rejection in BASE cleaner order, including disk-backed deduplication. "
                           "Profile signal overlaps are separate observations, not independent cleaner decisions.",
}
FEATURES = {"url", "email", "markdown", "code", "math", "markup", "emoji", "short",
            "ends_with_user", "digit_dense", "long_message", "long_dialogue", "rendered_over_window"}
SEVERE = {"invalid_json", "invalid_json_array", "file_read_error", "invalid_message_content",
          "illegal_control", "replacement_character"}
TOKEN_HISTOGRAMS = ("message_tokens", "dialogue_content_tokens", "dialogue_rendered_tokens")
HISTOGRAMS = (*TOKEN_HISTOGRAMS, "turns", "message_characters", "dialogue_characters",
              "dialogue_messages", *STRUCTURE_HISTOGRAMS, "question_characters", "answer_characters",
              "answer_question_ratio_percent")
DUPLICATE_LEVELS = ("exact", "normalized", "message", "paragraph")
LENGTH_BUCKETS = (1, 32, 128, 256, 512, 1024, 2048, 4096, 8192)
QUALITY_RATIOS = ("whitespace", "digits", "punctuation", "repeated_line_characters",
                  "repeated_sentences", "repeated_paragraph_characters",
                  *(f"character_ngram_{n}" for n in range(2, 6)),
                  *(f"token_ngram_{n}" for n in range(2, 5)))


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--source", metavar="NAME=PATH", action="append", default=[])
    parser.add_argument("--download-report", type=Path, help="HF downloader --check-json report")
    parser.add_argument("--download-root", type=Path)
    parser.add_argument("--split", metavar="NAME=GLOB", action="append", default=[])
    parser.add_argument("--split-input", metavar="SPLIT=PATH", action="append", default=[])
    parser.add_argument("--source-metadata", type=Path)
    parser.add_argument("--benchmark-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("base_dialogue_profile"))
    parser.add_argument("--source-format", choices=("auto", "lccc", "belle", "wildchat", "oasst", "sharegpt"), default="auto")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--tokenizer-fingerprint")
    parser.add_argument("--token-frequencies", action="store_true", help="count body Token IDs by role")
    parser.add_argument("--language-id", action="store_true", help="use optional langdetect profiles")
    parser.add_argument("--language-confidence", type=float, default=0.8)
    parser.add_argument("--language-min-letters", type=int, default=8)
    parser.add_argument("--language-mix-min-share", type=float, default=0.15)
    parser.add_argument("--common-han-file", type=Path, help="UTF-8 reference list of Han characters")
    parser.add_argument("--chinese-lexicon", type=Path, help="optional UTF-8 TSV of words and category labels")
    parser.add_argument("--han-growth", action="store_true", help="report cumulative distinct Han coverage")
    parser.add_argument("--simulate-cleaning", action="store_true", help="report ordered BASE cleaning outcomes")
    parser.add_argument("--simulation-policy", type=Path)
    parser.add_argument("--compare-cleaning-report", type=Path)
    parser.add_argument("--near-duplicates", action="store_true", help="screen lexical near-duplicate dialogues")
    parser.add_argument("--near-max-hamming", type=int, default=7)
    parser.add_argument("--near-min-jaccard", type=float, default=0.80)
    parser.add_argument("--near-candidate-limit", type=int, default=500)
    parser.add_argument("--semantic-sample-per-stratum", type=int, default=0,
                        help="export up to this many raw dialogue locators per semantic review stratum")
    parser.add_argument("--semantic-sample-seed", type=int, default=0)
    parser.add_argument("--sequence-length", "--training-window", type=int)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--long-message", type=int, default=4096)
    parser.add_argument("--long-dialogue", type=int, default=16384)
    parser.add_argument("--verify", type=Path, metavar="REPORT_DIR",
                        help="verify the published artifact hashes")
    args = parser.parse_args(argv)
    if args.verify is not None:
        return args
    if args.simulation_policy or args.compare_cleaning_report:
        args.simulate_cleaning = True
    if not 0 < args.language_confidence <= 1 or args.language_min_letters < 1:
        parser.error("language confidence must be in (0, 1] and minimum letters must be positive")
    if not 0 <= args.language_mix_min_share <= 0.5:
        parser.error("language mixture minimum share must be in [0, 0.5]")
    if args.semantic_sample_per_stratum < 0:
        parser.error("--semantic-sample-per-stratum must be nonnegative")
    if not 0 <= args.near_max_hamming <= 7:
        parser.error("--near-max-hamming must be in [0, 7] for the eight-band index")
    if not 0 < args.near_min_jaccard <= 1 or args.near_candidate_limit < 1:
        parser.error("near-duplicate Jaccard must be in (0, 1] and candidate limit must be positive")
    if args.download_report:
        if not args.download_root or not args.split or args.input or args.source or args.split_input:
            parser.error("--download-report requires --download-root and --split, and uses its own inputs")
    elif args.download_root or args.split or not (args.input or args.source or args.split_input):
        parser.error("provide --input/--source, or --download-report with --download-root and --split")
    for name in ("batch_size", "long_message", "long_dialogue", "sequence_length"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if (args.sequence_length or args.tokenizer_fingerprint or args.token_frequencies) and not args.tokenizer_dir:
        parser.error("window, fingerprint and frequency options require --tokenizer-dir")
    return args


def inputs_for(args):
    paths = [(str(path.resolve()), path, None) for path in args.input]
    for spec in args.source:
        source, separator, raw_path = spec.partition("=")
        if not (source.strip() and separator and raw_path):
            raise ValueError("--source expects NAME=PATH")
        paths.append((source, Path(raw_path), None))
    for spec in args.split_input:
        split, separator, raw_path = spec.partition("=")
        if not split.strip() or not separator or not raw_path:
            raise ValueError("--split-input expects SPLIT=PATH")
        path = Path(raw_path)
        paths.append((str(path.resolve()), path, split))
    inputs = []
    identities = []
    seen = set()
    for source, path, split in paths:
        path = path.resolve(strict=True)
        if path in seen:
            raise ValueError(f"input already supplied: {path}")
        if not path.is_file() or not path.name.lower().endswith(STRUCTURED_SUFFIXES):
            raise ValueError(f"expected a JSON, JSONL, JSONL.GZ or dialogue Parquet file: {path}")
        seen.add(path)
        size, digest, identity = input_fingerprint(path)
        inputs.append({"source": source, "path": str(path), "size": size, "sha256": digest})
        if split is not None:
            inputs[-1]["split"] = split
        identities.append(identity)
    return inputs, identities


def downloaded_inputs(download):
    from data.acquisition.download_hf_dataset_full import _file_digest

    inputs, identities = [], []
    for shard in download["shards"]:
        if shard["download_status"] != "verified_files":
            continue
        path = Path(shard["path"])
        if not path.is_file():
            shard["download_status"] = "missing_now"
            continue
        size, digest, identity = input_fingerprint(path)
        if (size != shard["bytes"]
                or (shard["sha256"] and digest != "sha256:" + shard["sha256"])
                or (shard["git_blob_sha1"] and _file_digest(path, git_blob=True) != shard["git_blob_sha1"])):
            shard["download_status"] = "changed_now"
            continue
        inputs.append({"source": download["repo_id"], "split": shard["split"], "shard": shard["shard"],
                       "path": str(path), "size": size, "sha256": digest})
        identities.append(identity)
    return inputs, identities


def input_fingerprint(path):
    path = Path(path)
    initial_stat = path.stat()
    before = file_stat_identity(initial_stat)
    digest = sha256_file(path)
    if before != file_stat_identity(path.stat()):
        raise ValueError(f"input changed while hashing: {path}")
    return initial_stat.st_size, "sha256:" + digest, before


def open_state(db, signature):
    db.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id = 1), signature TEXT)")
    with db:
        db.execute("INSERT OR IGNORE INTO identity VALUES (1, ?)", (signature,))
        if db.execute("SELECT signature FROM identity").fetchone()[0] != signature:
            raise ValueError("checkpoint inputs, rules, or tokenizer changed; choose a new --output-dir")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS progress (file INTEGER PRIMARY KEY, cursor INTEGER, complete INTEGER);
        CREATE TABLE IF NOT EXISTS metrics (
            file INTEGER, section TEXT, label TEXT, count INTEGER,
            PRIMARY KEY (file, section, label)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS observations (
            file INTEGER, cursor INTEGER, payload TEXT, PRIMARY KEY (file, cursor)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS record_index (
            file INTEGER, cursor INTEGER, line INTEGER, record INTEGER, raw_sha256 TEXT, normalized_sha256 TEXT,
            simulation TEXT,
            near_simhash TEXT, near_shingles BLOB,
            semantic_script TEXT, semantic_turns INTEGER, semantic_characters INTEGER,
            han_growth_chars TEXT, semantic_language TEXT,
            PRIMARY KEY (file, cursor)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS dialogue_language_composition (
            file INTEGER, cursor INTEGER, dialogue_script TEXT NOT NULL,
            total_messages INTEGER NOT NULL, user_messages INTEGER NOT NULL,
            assistant_messages INTEGER NOT NULL, counts TEXT NOT NULL,
            PRIMARY KEY (file, cursor)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS fingerprints (
            level TEXT, key TEXT, detail TEXT, file INTEGER, count INTEGER,
            PRIMARY KEY (level, key, detail, file)
        ) WITHOUT ROWID;
    """)
    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise ValueError("checkpoint database integrity check failed")


def save_batch(db, file_id, cursor, complete, metrics, keys, observations, records, compositions):
    with db:
        db.executemany("""
            INSERT INTO metrics VALUES (?, ?, ?, ?)
            ON CONFLICT DO UPDATE SET count = count + excluded.count
        """, ((file_id, section, str(label), count) for (section, label), count in metrics.items()))
        db.executemany("""
            INSERT INTO fingerprints VALUES (?, ?, ?, ?, ?)
            ON CONFLICT DO UPDATE SET count = count + excluded.count
        """, ((level, key, detail, file_id, count) for (level, key, detail), count in keys.items()))
        db.executemany("INSERT INTO observations VALUES (?, ?, ?)", observations)
        db.executemany("INSERT INTO record_index VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", records)
        db.executemany("INSERT INTO dialogue_language_composition VALUES (?, ?, ?, ?, ?, ?, ?)", compositions)
        db.execute("INSERT OR REPLACE INTO progress VALUES (?, ?, ?)", (file_id, cursor, complete))
    metrics.clear()
    keys.clear()
    observations.clear()
    records.clear()
    compositions.clear()


def read_records(path):
    try:
        yield from iter_profile_records(path)
    except (OSError, EOFError, zlib.error) as exc:
        yield {"file": str(path), "error_type": type(exc).__name__}, None, None, "file_read_error"


def profile_declared_metadata(raw, metrics):
    fields = raw if isinstance(raw, dict) else {}
    for name, aliases in {
        "id": ("id", "conversation_id", "conversation_hash", "message_tree_id"),
        "timestamp": ("timestamp", "created_at", "created_date"),
        "license": ("license",),
        "quality": ("quality", "quality_score", "labels"),
    }.items():
        if any(fields.get(alias) is not None and fields[alias] != "" for alias in aliases):
            metrics["upstream_present_fields", name] += 1
    declared = fields.get("synthetic")
    kind = "synthetic" if declared is True else "non_synthetic" if declared is False else "unknown"
    metrics["upstream_synthetic_declaration", kind] += 1
    for flag in ("toxic", "redacted"):
        value = fields.get(flag)
        label = "yes" if value is True else "no" if value is False else "unknown"
        metrics["upstream_" + flag, label] += 1


def collect(db, file_id, entry, identity, args, signals, composition, cleaner=None):
    from data.base.dialogue_cleaner import adapt_dialogue
    from data.base.prepare_base_dialogue import iter_records
    from data.base.dialogue_profile_simulation import assess
    if args.near_duplicates:
        from data.base.dialogue_profile_near import signature as near_signature

    resume, complete = db.execute("SELECT cursor, complete FROM progress WHERE file = ?",
                                  (file_id,)).fetchone() or (0, 0)
    if complete:
        return
    metrics = Counter()
    keys = Counter()
    observations = []
    records = []
    compositions = []
    repeated = OrderedDict()
    cursor = resume
    path = Path(entry["path"])
    if file_stat_identity(path.stat()) != identity:
        raise ValueError(f"input changed before profiling: {path}")

    def checkpoint(complete):
        if file_stat_identity(path.stat()) != identity:
            with db:
                # An interrupted file can be replayed only from its original
                # contents. Discard the affected file's untrusted aggregates.
                for table in ("progress", "metrics", "fingerprints", "observations", "record_index",
                              "dialogue_language_composition"):
                    db.execute(f"DELETE FROM {table} WHERE file = ?", (file_id,))
            raise ValueError(f"input changed during profiling: {path}")
        save_batch(db, file_id, cursor, complete, metrics, keys, observations, records, compositions)

    records_from_input = iter_records(path) if cleaner is not None else read_records(path)
    for cursor, (location, fingerprint, raw, reason) in enumerate(records_from_input, 1):
        if cursor <= resume:
            if reason == "file_read_error":
                raise OSError(f"{path}: cannot replay the checkpoint prefix")
            continue
        findings = []
        normalized_sha = None
        near = (None, None)
        delta, messages = {}, None

        def flag(name, scope, message=None):
            feature = name in FEATURES
            safety = name.split(":", 3) if name.startswith("safety:") else None
            finding = {"category": name, "reason": name, "module": scope,
                       "severity": "info" if feature else "high" if name in SEVERE else "review",
                       "review": not feature}
            if safety:
                _, category, severity, label = safety
                finding.update(category=category, reason=label, severity=severity, module="safety")
            if message is not None:
                finding["message"] = message
            findings.append(finding)
            metrics[scope + "_flags", name] += 1

        if reason is not None:
            metrics["counts", reason] += 1
        if reason != "file_read_error":
            metrics["counts", "records"] += 1
            if fingerprint:
                keys["exact", fingerprint, ""] += 1
            if reason is None:
                metrics["counts", "json_or_parquet_parsed"] += 1
                profile_declared_metadata(raw, metrics)
                try:
                    messages = adapt_dialogue(raw, args.source_format)
                except ValueError as exc:
                    reason = str(exc)
                    metrics["counts", "adapt_failed"] += 1
                else:
                    if isinstance(raw, dict) and ("prompt" in raw and "message_tree_id" in raw
                                                   and "messages" not in raw and "conversation" not in raw):
                        from data.dialogue_formats import oasst_tree

                        if args.source_format in ("auto", "oasst"):
                            _, nodes, leaves = oasst_tree(raw)
                            metrics["oasst_tree", "trees"] += 1
                            metrics["oasst_tree", "nodes"] += nodes
                            metrics["oasst_tree", "leaves"] += leaves
                            metrics["oasst_tree", "omitted_nodes"] += nodes - len(messages)
                    cached = repeated.get(fingerprint)
                    if cached is not None:
                        repeated.move_to_end(fingerprint)
                        delta, record_keys, tags, normalized_sha, near, language_detail = cached
                        metrics.update(delta)
                        for name, scope, message in tags:
                            flag(name, scope, message)
                    else:
                        delta, tags = Counter(), []

                        def observe(name, scope, message=None):
                            tags.append((name, scope, message))
                            flag(name, scope, message)

                        record_keys = signals.inspect(messages, delta, observe)
                        by_role = composition.dialogue(messages)
                        for role, counts in by_role.items():
                            delta.update({("language_composition_" + role, label): count
                                          for label, count in counts.items()})
                        script = next(label for section, label in delta if section == "dialogue_script")
                        language_detail = (script, len(messages), delta["roles", "user"], delta["roles", "assistant"],
                                           json.dumps(by_role["user"] + by_role["assistant"], sort_keys=True))
                        if args.benchmark_match:
                            kinds = {kind for message in messages if isinstance(message, dict)
                                     and isinstance(message.get("content"), str)
                                     for kind in args.benchmark_match(message["content"])}
                            for kind in sorted(kinds):
                                observe("benchmark_" + kind, "dialogue")
                            for kind in kinds:
                                delta["benchmark_match_counts", kind] += 1
                            delta["benchmark_match_counts", "matched_dialogues"] += bool(kinds)
                        metrics.update(delta)
                        normalized_sha = next((key for level, key, _ in record_keys if level == "normalized"), None)
                        if args.near_duplicates and normalized_sha is not None:
                            near = near_signature(messages)
                        if fingerprint and len(record_keys) <= 32 and len(tags) <= 16 and len(near[1] or b"") <= 8192:
                            repeated[fingerprint] = delta, record_keys, tags, normalized_sha, near, language_detail
                            if len(repeated) > 256:
                                repeated.popitem(last=False)
                    keys.update(record_keys)
                    compositions.append((file_id, cursor, *language_detail))
            else:
                metrics["counts", "parse_failed"] += 1
            simulation = (assess(messages, reason, signals, delta, findings, cleaner)
                          if args.simulate_cleaning else None)
            semantic = (None, None, None)
            semantic_language = None
            if (args.semantic_sample_per_stratum and normalized_sha is not None
                    and any(message["content"].strip() for message in messages)):
                values = {section: label for section, label in delta
                          if section in ("dialogue_script", "turns", "dialogue_characters")}
                semantic = values["dialogue_script"], values["turns"], values["dialogue_characters"]
                semantic_language = next((label for section, label in delta
                                          if section == "dialogue_detected_language_groups"), "unknown")
            records.append((file_id, cursor, location.get("line"), location.get("record"),
                            fingerprint, normalized_sha, simulation, *near, *semantic,
                            "".join(sorted(label for section, label in delta if section == "han_frequency"))
                            if args.han_growth and reason is None else None, semantic_language))
        if reason:
            flag(reason, "input")
        if findings:
            if reason != "file_read_error" and any(item["review"] for item in findings):
                metrics["counts", "review_records"] += 1
            row = {"sample_id": canonical_json_sha256([entry["source"], location, fingerprint]),
                   "source": entry["source"], **location, "raw_sha256": fingerprint, "findings": findings}
            observations.append((file_id, cursor, json.dumps(row, ensure_ascii=True)))
        if cursor % args.batch_size == 0:
            checkpoint(False)
            if cursor % (args.batch_size * 10) == 0:
                print(f"{path}: {cursor:,}", file=sys.stderr)
    checkpoint(True)


def report_metrics(rows, args):
    from data.base.dialogue_profile_signals import histogram

    sections = {}
    for section, label, count in rows:
        sections.setdefault(section, {})[label] = count
    by_role = {role: Counter(sections.pop("language_composition_" + role, {})) for role in ROLES}
    sections["language_composition"] = coverage(by_role["user"] + by_role["assistant"], args.language_id)
    sections["language_composition"]["by_role"] = {
        role: coverage(counts, args.language_id) for role, counts in by_role.items()
    }
    for section in HISTOGRAMS:
        counts = sections.get(section, {})
        sections[section] = (None if section in TOKEN_HISTOGRAMS and not args.tokenizer_dir else
                             histogram({int(key): count for key, count in counts.items()}))
    sections["length_buckets"] = {
        section: length_buckets(sections[section]) for section in HISTOGRAMS
    }
    quality = {}
    for name in QUALITY_RATIOS:
        if name.startswith("token_ngram_") and not args.tokenizer_dir:
            continue
        metrics = [sections.pop(f"quality_bucket_{name}_{unit}", {})
                   for unit in ("messages", "characters", "tokens")]
        quality[name] = [
            {"lower_percent": None if key == "undefined" else int(key),
             "upper_percent_exclusive": int(key) + 10 if key not in ("100", "undefined") else None,
             "messages": metrics[0].get(key, 0), "characters": metrics[1].get(key, 0),
             "tokens": metrics[2].get(key, 0) if args.tokenizer_dir else None}
            for key in [*(str(n) for n in range(0, 101, 10)), "undefined"]
        ]
    sections["message_quality_buckets"] = quality
    sections["ngram_repetition"] = {
        name: {"positions": total,
               "repeated_positions": (repeated := sections.get("ngram_repeated_positions", {}).get(name, 0)),
               "eligible_messages": sections.get("ngram_eligible_messages", {}).get(name, 0),
               "repeated_position_ratio": ratio(repeated, total)}
        for name, total in sections.get("ngram_positions", {}).items()
    }
    sections["rank_correlations"] = {
        name: binned_rank_correlation(sections.pop("rank_length_vs_" + name, {}))
        for name in ("character_ngram_3", "repeated_line_characters")
    }
    sections["threshold_simulation"] = {
        name: [
            {"threshold_percent": threshold, "eligible_messages": sum(row["messages"] for row in buckets[:-1]),
             "matched": {unit: (sum(row[unit] for row in buckets[:-1] if row["lower_percent"] >= threshold)
                                if unit != "tokens" or args.tokenizer_dir else None)
                         for unit in ("messages", "characters", "tokens")}}
            for threshold in (10, 30, 50, 70, 90)
        ] for name, buckets in quality.items()
    }
    counts = sections.setdefault("counts", {})
    for key in ("records", "json_or_parquet_parsed", "parse_failed", "adapt_failed", "dialogues",
                "messages", "text_messages", "review_records", "file_read_error"):
        counts.setdefault(key, 0)
    role_totals = sections.get("roles", {})
    sections["role_summary"] = {
        role: {
            "messages": count, "text_messages": (n := sections.get("role_text_messages", {}).get(role, 0)),
            "empty_messages": (empty := sections.get("role_empty_messages", {}).get(role, 0)),
            "empty_text_ratio": ratio(empty, n),
            "mean_characters": ratio(sections.get("role_characters", {}).get(role, 0), n),
            "mean_tokens": ratio(sections.get("role_tokens", {}).get(role, 0), n) if args.tokenizer_dir else None,
        } for role, count in role_totals.items()
    }
    qa = sections.get("qa_counts", {})
    sections["unanswered_user_block_ratio"] = ratio(qa.get("unanswered_user_blocks", 0),
                                                    qa.get("nonempty_user_blocks", 0))
    structure = sections.get("text_structure_counts", {})
    sections["text_structure_ratios"] = {
        "blank_line_ratio": ratio(structure.get("blank_lines", 0), structure.get("lines", 0)),
        "list_line_ratio": ratio(structure.get("list_lines", 0), structure.get("lines", 0)),
        **{key + "_ratio": ratio(structure.get(key, 0), structure.get("sentences", 0))
           for key in ("sentences_with_terminal_punctuation", "short_sentences", "long_sentences")},
    }
    if (counts["records"] != counts["json_or_parquet_parsed"] + counts["parse_failed"]
            or counts["json_or_parquet_parsed"] != counts["dialogues"] + counts["adapt_failed"]
            or counts["messages"] != sum(sections.get("roles", {}).values())
            or counts["text_messages"] != sections["message_characters"]["count"]
            or sections["message_characters"]["total"] != sections["dialogue_characters"]["total"]
            or sections["dialogue_characters"]["total"] != sum(sections.get("characters", {}).values())):
        raise ValueError("profile totals failed reconciliation")
    sections["character_distribution"] = distribution(sections.get("characters", {}))
    han = sections.get("han_frequency", {})
    sections["han_summary"] = {
        "distinct": len(han), "occurrences": sum(han.values()),
        "hapax_characters": sum(count == 1 for count in han.values()),
    }
    if args.common_han is not None:
        present = len(args.common_han.intersection(han))
        sections["han_summary"]["reference_coverage"] = {
            "reference_size": len(args.common_han), "present": present, "ratio": present / len(args.common_han),
        }
    generic = sections.setdefault("generic_replies", {})
    generic["message_ratio"] = ratio(generic.get("messages", 0), sections.get("role_text_messages", {}).get("assistant", 0))
    generic["token_ratio"] = (ratio(generic.get("tokens", 0), sections.get("role_tokens", {}).get("assistant", 0))
                              if args.tokenizer_dir else None)
    for scope, units in (("dialogue", counts["dialogues"]), ("message", counts["text_messages"])):
        lengths = sections[f"{scope}_characters"]
        token_lengths = sections["message_tokens" if scope == "message" else "dialogue_content_tokens"]
        if (sum(sections.get(scope + "_script", {}).values()) != units
                or sum(sections.get(scope + "_script_characters", {}).values()) != lengths["total"]
                or (token_lengths is not None and sum(sections.get(scope + "_script_tokens", {}).values())
                    != token_lengths["total"])):
            raise ValueError(f"{scope} script totals failed reconciliation")
        for category in ("script", "primary_script", "auxiliary_script", "han_style"):
            section = f"{scope}_{category}"
            char_totals = sections.get(section + "_characters", {})
            token_totals = sections.get(section + "_tokens", {})
            rows = {}
            for label, value in sections.get(section, {}).items():
                chars = char_totals.get(label, 0)
                tokens = token_totals.get(label, 0) if token_lengths is not None else None
                rows[label] = {
                    "count": value, "ratio": ratio(value, units), "characters": chars,
                    "character_ratio": ratio(chars, lengths["total"]), "tokens": tokens,
                    "token_ratio": ratio(tokens, token_lengths["total"]) if tokens is not None else None,
                }
            sections[section + "_distribution"] = rows
    sections["language_identification"] = {
        "status": "enabled" if args.language_id else "disabled",
        "detector": "langdetect" if args.language_id else None,
        "minimum_confidence": args.language_confidence if args.language_id else None,
        "minimum_letters": args.language_min_letters if args.language_id else None,
        "minimum_paragraph_language_share": args.language_mix_min_share if args.language_id else None,
    }
    sections["flag_distribution"] = {
        scope: distribution(sections.get(scope + "_flags", {}), denominator)
        for scope, denominator in (("message", counts["messages"]), ("dialogue", counts["dialogues"]),
                                   ("input", counts["records"] + counts["file_read_error"]))
    }
    content = sections["dialogue_content_tokens"]
    rendered = sections["dialogue_rendered_tokens"]
    if content is not None:
        if content["total"] != sections["message_tokens"]["total"]:
            raise ValueError("message and dialogue content token totals differ")
        sections["characters_per_content_token"] = ratio(sections["dialogue_characters"]["total"],
                                                          content["total"])
        sections["characters_per_rendered_token"] = ratio(counts.get("rendered_characters", 0),
                                                           rendered["total"])
        sections["rendered_unavailable"] = counts["dialogues"] - rendered["count"]
        sections["rendered_character_token_baseline"] = {
            "scope": "one token per rendered Unicode code point, excluding BOS",
            "character_tokens": counts.get("rendered_characters", 0), "actual_tokens": rendered["total"],
            "actual_to_character_ratio": ratio(rendered["total"], counts.get("rendered_characters", 0)),
        }
        sections["training_windows"] = []
        for window in sorted({512, 1024, 2048, 4096} | ({args.sequence_length} if args.sequence_length else set())):
            too_long = [(length + 1, n) for length, n in rendered["histogram"].items() if length + 1 > window]
            over = sum(n for _, n in too_long)
            sections["training_windows"].append({
                "window": window, "documents": rendered["count"], "complete_documents": rendered["count"] - over,
                "complete_ratio": ratio(rendered["count"] - over, rendered["count"]),
                "oversized_document_tokens": sum(length * n for length, n in too_long),
                "one_window_excess_tokens": sum((length - window) * n for length, n in too_long),
            })
        if args.token_frequencies:
            frequencies = sections.setdefault("token_id_frequency", {})
            if sum(frequencies.values()) != content["total"]:
                raise ValueError("Token ID frequencies do not reconcile with body Token totals")
            sections["token_frequency_summary"] = {
                "used_ids": len(frequencies), "unseen_ids": args.vocabulary_size - len(frequencies),
                "ids_with_one_occurrence": sum(n == 1 for n in frequencies.values()),
                "top_100": sorted(frequencies.items(), key=lambda item: (-item[1], int(item[0])))[:100],
            }
        if args.sequence_length:
            rendered["window"] = args.sequence_length
            rendered["window_boundary_tokens"] = 1
            rendered["over_window"] = sum(n for length, n in rendered["histogram"].items()
                                          if length + 1 > args.sequence_length)
            rendered["over_window_ratio"] = ratio(rendered["over_window"], rendered["count"])
    return sections


def length_buckets(summary):
    if summary is None:
        return None
    edges = (0, *LENGTH_BUCKETS, None)
    bins = [{"lower": low, "upper_exclusive": high, "count": 0}
            for low, high in zip(edges, edges[1:])]
    for length, count in summary["histogram"].items():
        bins[bisect_right(LENGTH_BUCKETS, length)]["count"] += count
    for bucket in bins:
        bucket["ratio"] = ratio(bucket["count"], summary["count"])
    return bins


def ratio(value, denominator):
    return value / denominator if denominator else None


def distribution(values, denominator=None):
    total = sum(values.values()) if denominator is None else denominator
    return {label: {"count": count, "ratio": ratio(count, total)} for label, count in values.items()}


def duplicates(db, file_ids=None):
    where = "" if file_ids is None else f"WHERE file IN ({','.join('?' for _ in file_ids)})"
    parameters = () if file_ids is None else file_ids
    results = {}
    rows = db.execute(f"""
        SELECT level, SUM(n), COUNT(*), SUM(n > 1), SUM(n - 1)
        FROM (SELECT level, SUM(count) AS n FROM fingerprints {where}
              GROUP BY level, key, detail)
        GROUP BY level
    """, parameters)
    for level, occurrences, unique, groups, excess in rows:
        if level in DUPLICATE_LEVELS:
            results[level] = {"occurrences": occurrences, "unique": unique,
                              "duplicate_groups": groups, "duplicate_occurrences": excess,
                              "duplicate_ratio": ratio(excess, occurrences)}
    for level in DUPLICATE_LEVELS:
        results.setdefault(level, {"occurrences": 0, "unique": 0, "duplicate_groups": 0,
                                   "duplicate_occurrences": 0, "duplicate_ratio": None})
    return results


def duplicate_relationships(db, sources):
    db.execute("CREATE TEMP TABLE profile_sources (file INTEGER PRIMARY KEY, source TEXT)")
    db.executemany("INSERT INTO profile_sources VALUES (?, ?)",
                   ((file_id, source) for source, file_ids in sources.items() for file_id in file_ids))
    cross = [
        {"level": level, "source_a": a, "source_b": b, "shared_keys": count}
        for level, a, b, count in db.execute("""
            WITH source_keys AS (
                SELECT level, key, source FROM fingerprints JOIN profile_sources USING (file)
                WHERE level IN ('exact', 'normalized', 'message', 'paragraph')
                GROUP BY level, key, source
            )
            SELECT a.level, a.source, b.source, COUNT(*)
            FROM source_keys a JOIN source_keys b ON a.level = b.level AND a.key = b.key
            WHERE a.source < b.source
            GROUP BY a.level, a.source, b.source ORDER BY a.level, a.source, b.source
        """)
    ]
    results = {"cross_source": cross}
    for label, column in (("question", "key"), ("answer", "detail")):
        results["diverse_" + label + "_groups"] = db.execute(f"""
            SELECT COUNT(*) FROM (
                SELECT {column} FROM fingerprints WHERE level = 'question_answer'
                GROUP BY {column} HAVING COUNT(DISTINCT {"detail" if column == "key" else "key"}) > 1
            )
        """).fetchone()[0]
        results["frequent_" + label + "s"] = [
            {"sha256": key, "occurrences": count} for key, count in db.execute(f"""
                SELECT {column}, SUM(count) AS n FROM fingerprints WHERE level = 'question_answer'
                GROUP BY {column} HAVING n > 1 ORDER BY n DESC, {column} LIMIT 100
            """)
        ]
        if label == "answer":
            frequency_distribution = [
                {"occurrences_per_answer": occurrences, "distinct_answers": distinct,
                 "answer_blocks": occurrences * distinct}
                for occurrences, distinct in db.execute("""
                    SELECT n, COUNT(*) FROM (
                        SELECT SUM(count) AS n FROM fingerprints WHERE level = 'question_answer' GROUP BY detail
                    ) GROUP BY n ORDER BY n
                """)
            ]
            total = sum(row["answer_blocks"] for row in frequency_distribution)
            results["answer_block_concentration"] = {
                "answer_blocks": total,
                "distinct_answers": sum(row["distinct_answers"] for row in frequency_distribution),
                "repeated_answer_block_ratio": ratio(
                    sum(row["answer_blocks"] for row in frequency_distribution if row["occurrences_per_answer"] > 1),
                    total),
                "top_answer_ratio": ratio(results["frequent_answers"][0]["occurrences"] if
                                          results["frequent_answers"] else min(total, 1), total),
                "frequency_distribution": frequency_distribution,
            }
    return results


def build_report(db, inputs, args, download=None):
    from data.base.dialogue_profile_inputs import split_overlap
    def metrics(file_ids=None):
        where = "" if file_ids is None else f"WHERE file IN ({','.join('?' for _ in file_ids)})"
        return report_metrics(db.execute(f"""
            SELECT section, label, SUM(count) FROM metrics {where}
            GROUP BY section, label ORDER BY section, label
        """, () if file_ids is None else file_ids), args)

    sources = {}
    for file_id, entry in enumerate(inputs):
        sources.setdefault(entry["source"], []).append(file_id)
    by_source = []
    for source, file_ids in sources.items():
        files = []
        for index in file_ids:
            counts = dict(db.execute("SELECT label, count FROM metrics WHERE file = ? AND section = 'counts'",
                                     (index,)))
            files.append({**inputs[index], "counts": counts, "metrics": metrics([index])})
        by_source.append({"source": source, "files": files, "upstream_metadata": args.upstream_metadata.get(source),
                          "metrics": metrics(file_ids), "duplicates": duplicates(db, file_ids)})
    report = {
        "schema": SCHEMA, "definitions": NOTICE, "dataset": metrics(), "sources": by_source,
        "duplication": {**duplicates(db), **duplicate_relationships(db, sources)},
    }
    report["text_validation"] = {"version": TEXT_VALIDATION_VERSION, "rules": TEXT_RULE_VERSIONS,
                                 "mode": "observation"}
    report["duplication"]["cross_split"] = split_overlap(db, inputs)
    if args.han_growth:
        from data.base.dialogue_profile_inputs import han_coverage_growth

        report["han_coverage_growth"] = han_coverage_growth(db, args.common_han)
    if args.benchmark_settings:
        report["benchmark_screening"] = args.benchmark_settings
    if args.near_duplicates:
        from data.base.dialogue_profile_near import screen

        report["duplication"]["near"] = screen(db, inputs, args.near_max_hamming,
                                               args.near_min_jaccard, args.near_candidate_limit)
    else:
        report["duplication"]["near"] = {"status": "disabled"}
    if args.simulate_cleaning:
        from data.base.dialogue_profile_simulation import compare_cleaning, report as simulation_report

        simulation = simulation_report(db, inputs, args.tokenizer_dir is not None, args.cleaning_policy)
        if args.actual_cleaning is not None:
            simulation["actual_comparison"] = compare_cleaning(simulation, args.actual_cleaning,
                                                              inputs, args.source_format, args.tokenizer_identity)
        report["cleaning_simulation"] = simulation
    dialogue_total = report["dataset"]["counts"]["dialogues"]
    source_sizes = [row["metrics"]["counts"]["dialogues"] for row in by_source]
    report["source_concentration"] = {
        "dialogue_shares": {row["source"]: ratio(row["metrics"]["counts"]["dialogues"], dialogue_total)
                            for row in by_source},
        "dialogue_hhi": (sum((row["metrics"]["counts"]["dialogues"] / dialogue_total) ** 2
                             for row in by_source) if dialogue_total else None),
        "top1_dialogue_share": ratio(max(source_sizes, default=0), dialogue_total),
        "top5_dialogue_share": ratio(sum(sorted(source_sizes, reverse=True)[:5]), dialogue_total),
    }
    if download:
        file_ids = {entry["shard"]: index for index, entry in enumerate(inputs)}
        counts_by_file = {row["shard"]: row["counts"] for source in by_source for row in source["files"]}
        splits = []
        for split in download["declared_splits"]:
            shards = []
            included = []
            for shard in download["shards"]:
                if shard["split"] != split:
                    continue
                key = shard["shard"]
                counts = counts_by_file.get(key, {})
                status = shard["download_status"]
                if key in file_ids:
                    included.append(file_ids[key])
                    status = ("read_incomplete" if counts.get("file_read_error")
                              or counts.get("invalid_json_array") else "profiled")
                shards.append({"shard": key, "status": status, "records_read": counts.get("records", 0)})
            expected = len(shards)
            profiled = sum(row["status"] == "profiled" for row in shards)
            records = sum(row["records_read"] for row in shards)
            declared = args.upstream_metadata.get(download["repo_id"], {}).get("split_records", {}).get(split)
            splits.append({"split": split, "expected_shards": expected, "profiled_shards": profiled,
                           "shard_coverage_ratio": ratio(profiled, expected), "expected_records": declared,
                           "records_read": records, "record_coverage_ratio": ratio(records, declared),
                           "shards": shards, "metrics": metrics(included)})
        report["download_source"] = {key: value for key, value in download.items() if key != "shards"}
        report["splits"] = splits
    elif any("split" in entry for entry in inputs):
        report["splits"] = []
        for split in dict.fromkeys(entry["split"] for entry in inputs if "split" in entry):
            indices = [i for i, entry in enumerate(inputs) if entry.get("split") == split]
            summary = metrics(indices)
            report["splits"].append({"split": split, "metrics": summary, "expected_shards": None,
                                     "profiled_shards": None, "shard_coverage_ratio": None,
                                     "expected_records": None, "records_read": summary["counts"]["records"],
                                     "record_coverage_ratio": None, "shards": []})
    return report


def main(argv=None):
    started = perf_counter()
    args = parse_args(argv)
    from data.base.dialogue_profile_report import publish, verify_report

    if args.verify is not None:
        verify_report(args.verify)
        return
    from data.base.dialogue_profile_signals import Signals
    from data.base.dialogue_profile_inputs import benchmark_screen, source_metadata
    from data.base.dialogue_profile_simulation import SIMULATION_STATE_VERSION, load_policy, simulation_cleaner
    from nanochat.fingerprints import strict_json_loads

    download = None
    if args.download_report:
        from data.base.dialogue_profile_download import load_download_sources

        download = load_download_sources(args.download_report, args.download_root, args.split)
        inputs, identities = downloaded_inputs(download)
    else:
        inputs, identities = inputs_for(args)
    if args.simulate_cleaning:
        ordered = sorted(zip(inputs, identities, strict=True),
                         key=lambda pair: pair[0].get("split") in ("val", "validation"))
        inputs = [entry for entry, _ in ordered]
        identities = [identity for _, identity in ordered]
    output = args.output_dir.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"report already exists: {output}")
    work = output.with_name("." + output.name + ".checkpoint")
    if work.is_symlink() or any(Path(entry["path"]).is_relative_to(work.resolve()) for entry in inputs):
        raise ValueError("checkpoint must be separate from all input files")
    tokenizer = None
    args.tokenizer_identity = None
    detector = language_detector(args.language_confidence, args.language_min_letters) if args.language_id else None
    if detector:
        detector = short_cache(detector)
    args.upstream_metadata = source_metadata(args.source_metadata)
    args.benchmark_match, args.benchmark_settings = benchmark_screen(args.benchmark_jsonl) if args.benchmark_jsonl else (None, None)
    args.cleaning_policy = load_policy(args.simulation_policy) if args.simulate_cleaning else None
    args.actual_cleaning = (strict_json_loads(args.compare_cleaning_report.read_bytes(),
                                           source=args.compare_cleaning_report)
                            if args.compare_cleaning_report else None)
    if args.actual_cleaning is not None and not isinstance(args.actual_cleaning, dict):
        raise ValueError("cleaning comparison report must be an object")
    settings = {
        "source_format": args.source_format, "sequence_length": args.sequence_length,
        "long_message": args.long_message, "long_dialogue": args.long_dialogue,
        "regex": version("regex"), "opencc": version("opencc"),
        "language_id": version("langdetect") if detector else None,
        "language_confidence": args.language_confidence if detector else None,
        "language_min_letters": args.language_min_letters if detector else None,
        "language_mix_min_share": args.language_mix_min_share if detector else None,
        "upstream_metadata": args.upstream_metadata,
        "han_growth": args.han_growth,
        "benchmark": args.benchmark_settings,
        "token_frequencies": args.token_frequencies,
        "simulate_cleaning": args.simulate_cleaning,
        "cleaning_policy": args.cleaning_policy,
        "cleaning_comparison_sha256": canonical_json_sha256(args.actual_cleaning) if args.actual_cleaning else None,
        "near_duplicates": {"max_hamming": args.near_max_hamming, "min_jaccard": args.near_min_jaccard,
                            "candidate_limit": args.near_candidate_limit} if args.near_duplicates else None,
        "semantic_sampling": {"per_stratum": args.semantic_sample_per_stratum,
                              "seed": args.semantic_sample_seed} if args.semantic_sample_per_stratum else None,
    }
    settings["language_composition"] = {
        "algorithm_version": ALGORITHM_VERSION,
        "unicode_normalization": "NFKC",
        "han_evidence": "Chinese wording or a simplified glyph distinct from OpenCC t2jp",
        "language_id_enabled": args.language_id,
        "detector": "langdetect" if detector else None,
        "detector_version": settings["language_id"],
        "detector_seed": 0 if detector else None,
        "opencc_version": settings["opencc"],
        "minimum_confidence": args.language_confidence,
        "minimum_letters": args.language_min_letters,
        "minimum_language_share": args.language_mix_min_share,
        "denominator": "User and assistant messages with non-blank string content, including non-prose.",
        "role_denominator": "Non-blank string messages in the specified role; system is counted separately.",
        "dialogue_script_source": "existing dialogue_script label",
    }
    lexical_count = None
    if args.chinese_lexicon:
        from data.base.dialogue_profile_corpus import lexical_dictionary

        digest = sha256_file(args.chinese_lexicon)
        lexical_count = lexical_dictionary(args.chinese_lexicon)
        if sha256_file(args.chinese_lexicon) != digest:
            raise ValueError("Chinese lexicon changed while loading")
        settings["lexicon_sha256"] = "sha256:" + digest
    if args.simulate_cleaning:
        from data.base.prepare_base_dialogue import RULE_VERSION

        settings["cleaner_rules"] = RULE_VERSION
        settings["simulation_state_version"] = SIMULATION_STATE_VERSION
    args.common_han = None
    if args.common_han_file:
        from data.base.dialogue_profile_corpus import HAN
        from hashlib import sha256

        raw_reference = args.common_han_file.read_bytes()
        reference = set("".join(raw_reference.decode("utf-8-sig").split()))
        if not reference or not all(HAN.fullmatch(char) for char in reference):
            raise ValueError("--common-han-file must contain only Han characters and whitespace")
        args.common_han = reference
        settings["common_han_sha256"] = "sha256:" + sha256(raw_reference).hexdigest()
    if args.tokenizer_dir:
        from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

        tokenizer, _ = load_tokenizer_from_dir(args.tokenizer_dir)
        args.tokenizer_identity = tokenizer.semantic_fingerprint
        args.vocabulary_size = tokenizer.get_vocab_size()
        settings["tokenizer_fingerprint"] = tokenizer.semantic_fingerprint
        settings["tokenizer_normalization"] = tokenizer.normalization
        settings["tokenizer_pretokenizer"] = tokenizer.pretokenizer_contract
        settings["tiktoken"] = version("tiktoken")
        if args.tokenizer_fingerprint and args.tokenizer_fingerprint != tokenizer.semantic_fingerprint:
            raise ValueError("tokenizer fingerprint mismatch")
    signature = canonical_json_sha256([SCHEMA, inputs, settings, download])
    work.mkdir(parents=True, exist_ok=True)
    if any((work / name).is_symlink() for name in ("lock.sqlite", "state.sqlite")):
        raise ValueError("checkpoint databases cannot be symbolic links")
    with closing(sqlite3.connect(work / "lock.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        if output.exists():
            raise FileExistsError(f"report already exists: {output}")
        with closing(sqlite3.connect(work / "state.sqlite")) as db:
            db.execute("PRAGMA temp_store = FILE")
            open_state(db, signature)
            signals = Signals(tokenizer, args.sequence_length, args.long_message, args.long_dialogue,
                              detect_language=detector, token_frequencies=args.token_frequencies,
                              lexical_count=lexical_count, language_mix_min_share=args.language_mix_min_share)
            composition = LanguageComposition(signals, detector, args.language_mix_min_share,
                                              minimum_letters=args.language_min_letters)
            cleaner = simulation_cleaner(signals, args.cleaning_policy) if args.simulate_cleaning else None
            scanning = perf_counter()
            for file_id, (entry, identity) in enumerate(zip(inputs, identities, strict=True)):
                collect(db, file_id, entry, identity, args, signals, composition, cleaner)
            analyzed = perf_counter()
            for entry, identity in zip(inputs, identities, strict=True):
                if input_fingerprint(entry["path"]) != (entry["size"], entry["sha256"], identity):
                    raise ValueError(f"input changed during profiling: {entry['path']}")
            report = build_report(db, inputs, args, download)
            report["language_composition_settings"] = settings["language_composition"]
            if download:
                incomplete = any(not row["expected_shards"] or row["profiled_shards"] != row["expected_shards"]
                                 for row in report["splits"])
            else:
                incomplete = False
            manifest = {
                "schema": SCHEMA, "rules": SCHEMA, "inputs": inputs, "settings": settings,
                "batch_size": args.batch_size, "signature": signature,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "timing_seconds": {
                    "setup": scanning - started, "scan_and_checkpoint": analyzed - scanning,
                    "tokenizer_encoding_in_scan": signals.tokenizer_seconds if tokenizer else None,
                    "input_recheck_and_aggregation": perf_counter() - analyzed,
                },
                "status": "partial" if incomplete or any(report["dataset"]["counts"].get(reason) for reason in
                                           ("file_read_error", "invalid_json_array")) else "complete",
            }
            if download:
                manifest["download_source"] = report["download_source"]
            with TemporaryDirectory(prefix="publish-", dir=work) as staging:
                directory = Path(staging) / "report"
                directory.mkdir()
                publish(directory, report, manifest, db)
                directory.rename(output)
    print(output)
    if manifest["status"] == "partial":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
