"""Train a byte-level BPE tokenizer and publish its sampling provenance."""

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from importlib.metadata import version
from itertools import chain
from pathlib import Path

import pyarrow.parquet as pq
import regex
import torch

from nanochat.dataset import DATASET_SPLITS, _dataset_directories, _parquet_files, add_dataset_path_argument, get_parquet_paths
from nanochat.tokenizer import (
    CHAT_TOKENS,
    ISN_TOKENS, MULTIMODAL_TOKENS, RustBPETokenizer, SPLIT_PATTERN, SPECIAL_TOKENS,
    TOKENIZER_MODES, TOKENIZER_SNAPSHOT_FILENAME, TokenizerTrainingConfig, _BYTE_VOCAB_SIZE,
    get_token_bytes, get_tokenizer_dir, legacy_special_token_layout, read_tokenizer_config, read_tokenizer_manifest,
    tokenizer_artifact_info, tokenizer_behavior,
)
from nanochat.tokenizer_dictionary import (
    MAX_CORPUS_SHARE_DENOMINATOR, dictionary_coverage, dictionary_supplement, load_dictionary,
)


MANIFEST_VERSION = 2
SAMPLING_POLICY_VERSION = 2
SAMPLED_TEXT_STREAM_PREFIX = b"nanochat-sampled-text-v1\x00"
TOKENIZER_OUTPUTS = (TOKENIZER_SNAPSHOT_FILENAME, "token_bytes.pt")
REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ARCHIVE = Path("docs") / "分词器评估"
EVALUATION_REPORTS = ("tokenizer_benchmark.json", "tokenizer_evaluation.json")
LENGTH_CUTOFFS = (16, 64, 256, 1024, 4096)
LENGTH_LABELS = ("1-15", "16-63", "64-255", "256-1023", "1024-4095", "4096+")
HAN_CHARACTER = regex.compile(r"\p{Han}")
TOKEN_BYTE_CUTOFFS = (2, 3, 4, 8, 16, 32)
TOKEN_BYTE_LABELS = ("1", "2", "3", "4-7", "8-15", "16-31", "32+")


def canonical_sha256(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def quota_budgets(quotas_path, max_chars):
    if quotas_path is None:
        return None
    from nanochat.training_routes.admission import parse_training_row
    raw = parse_training_row(quotas_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("quota JSON must be a nonempty label-to-fraction map")
    shares = {}
    for label, value in raw.items():
        if not isinstance(label, str) or not label or isinstance(value, bool):
            raise ValueError("quota labels must be nonempty strings with numeric fractions")
        try:
            share = Fraction(str(value))
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            raise ValueError(f"invalid quota for {label!r}") from error
        if share < 0:
            raise ValueError("quota fractions must be nonnegative")
        shares[label] = share
    if sum(shares.values()) != 1:
        raise ValueError("quota fractions must sum exactly to one")
    budgets = {label: int(max_chars * share) for label, share in shares.items()}
    eligible = sorted(label for label, share in shares.items() if share > 0)
    remainder = max_chars - sum(budgets.values())
    for label in eligible[:remainder]:
        budgets[label] += 1
    return budgets


def _file_stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        initial = _file_stamp(os.fstat(stream.fileno()))
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if _file_stamp(path.stat()) != initial:
        raise ValueError(f"File changed during tokenizer verification: {path}")
    return {"size": initial[2], "sha256": digest.hexdigest()}


def _fallback_source(path):
    return path.parent.parent.name if path.parent.name == "train" else path.parent.name


def _may_use_fallback_source(path):
    """Omit the path-derived label only when Parquet metadata proves it is unused."""
    try:
        with pq.ParquetFile(path) as parquet:
            if not parquet.num_row_groups:
                return False
            first = parquet.metadata.row_group(0)
            source_index = next((i for i in range(first.num_columns)
                                 if first.column(i).path_in_schema == "source_id"), None)
            if source_index is None:
                return True
            for group_index in range(parquet.num_row_groups):
                group = parquet.metadata.row_group(group_index)
                if not group.num_rows:
                    continue
                stats = group.column(source_index).statistics
                if (stats is None or not stats.has_min_max or stats.null_count != 0
                        or not isinstance(stats.min, str) or not stats.min):
                    return True
            return False
    except (OSError, ValueError):
        # A changed shard still has a distinguishable content identity. The
        # iterator reports invalid Parquet if a fresh run attempts to read it.
        return True


def _held_out_shard_ids(roots):
    """Identify held-out files, including aliases of the same physical shard."""
    identities = set()
    for root in roots:
        if any((root / split).is_dir() for split in DATASET_SPLITS):
            paths = chain.from_iterable(_parquet_files(root / split, recursive=True) for split in ("val", "test"))
        else:
            # Flat datasets reserve the last shard in filename order for validation.
            paths = _parquet_files(root)[-1:]
        for path in paths:
            stat = os.stat(path)
            identities.add((stat.st_dev, stat.st_ino))
    return identities


def sampling_inputs(dataset_paths, root_ids=None):
    """Bind the precise shard order, physical files and effective source labels."""
    roots = list(_dataset_directories(dataset_paths))
    if root_ids is not None:
        if (len(root_ids) != len(roots) or len(set(root_ids)) != len(root_ids)
                or any(not value or value != value.strip()
                       or any(ord(char) < 32 for char in value) for value in root_ids)):
            raise ValueError("--dataset-root-id requires one unique, nonempty ID per dataset path")
    elif len(roots) == 1:
        root_ids = ["root"]
    else:
        root_ids = ["local:" + canonical_sha256(root.resolve().as_posix()) for root in roots]

    held_out = _held_out_shard_ids(roots)
    train_identities = set()
    paths, stamps, ordered, labels, resolved_shards = [], [], [], [], {}
    for root, root_id in zip(roots, root_ids):
        resolved_root = root.resolve()
        root_path = Path(os.path.abspath(root))
        for value in get_parquet_paths("train", [root]):
            path = Path(value)
            relative = Path(os.path.abspath(path)).relative_to(root_path).as_posix()
            resolved = path.resolve()
            if (root / "train").is_dir() and not resolved.is_relative_to(resolved_root / "train"):
                raise ValueError(f"Tokenizer shard is outside its declared Train partition: {path}")
            if not resolved.is_relative_to(resolved_root):
                raise ValueError(f"Tokenizer shard is outside declared root {root_id!r}: {path}")
            stamp = _file_stamp(path.stat())
            if stamp[:2] in held_out:
                raise ValueError(f"Tokenizer shard aliases a held-out shard: {path}")
            key = root_id, relative
            if key in resolved_shards:
                if resolved_shards[key] != resolved:
                    raise ValueError(f"Conflicting tokenizer shard mapping for {root_id!r}: {relative}")
                raise ValueError(f"Duplicate tokenizer shard mapping for {root_id!r}: {relative}")
            if stamp[:2] in train_identities:
                raise ValueError(f"Tokenizer shard aliases another Train shard: {path}")
            train_identities.add(stamp[:2])
            resolved_shards[key] = resolved
            paths.append(path)
            stamps.append(stamp)
            ordered.append((root_id, relative, file_record(path)["sha256"]))
            if _may_use_fallback_source(path):
                labels.append((root_id, relative, _fallback_source(path)))
    _check_shard_stamps(paths, stamps)
    return paths, stamps, {
        "ordered_root_ids": list(root_ids),
        "ordered_shards_sha256": canonical_sha256(ordered),
        "shard_set_sha256": canonical_sha256(sorted(ordered)),
        "source_labels_sha256": canonical_sha256(sorted(labels)),
    }


def _check_shard_stamps(paths, stamps):
    for path, stamp in zip(paths, stamps):
        if _file_stamp(path.stat()) != stamp:
            raise ValueError(f"Tokenizer source shard changed during sampling: {path}")


def _check_sampling_inventory(dataset_paths, paths, stamps):
    roots = list(_dataset_directories(dataset_paths))
    current = [Path(path) for path in get_parquet_paths("train", roots)]
    if current != paths:
        raise ValueError("Tokenizer Train shard inventory changed during sampling")
    held_out = _held_out_shard_ids(roots)
    if any(stamp[:2] in held_out for stamp in stamps):
        raise ValueError("Tokenizer Train shard aliases a held-out shard during sampling")
    _check_shard_stamps(paths, stamps)


def sample_stats():
    return {
        "characters": 0, "documents": 0, "utf8_bytes": 0, "examined_rows": 0,
        "skipped_empty": 0, "whitespace_only_document": 0, "whitespace_only_window": 0,
        "by_source": Counter(), "by_domain": Counter(), "by_quota": Counter(),
        "by_language": Counter(), "selected_length_groups": Counter(), "unlabeled_unicode_categories": Counter(),
        "han_characters": 0, "han_unique": set(),
        "unicode_analysis_seconds": 0.0,
        "stream_digest": hashlib.sha256(SAMPLED_TEXT_STREAM_PREFIX),
    }


def text_iterator(paths, budgets, stats, *, seed, doc_cap, max_chars, quota_field):
    """Preserve the seeded shuffle and yield only the final cropped text windows."""
    rng = random.Random(seed)
    files = list(paths)
    rng.shuffle(files)
    for path in files:
        path = Path(path)
        with pq.ParquetFile(path) as parquet:
            available = set(parquet.schema_arrow.names)
            if "text" not in available:
                raise ValueError(f"Tokenizer source has no text column: {path}")
            columns = [name for name in ("text", "source_id", "domain", "language") if name in available]
            groups = list(range(parquet.num_row_groups))
            rng.shuffle(groups)
            for group in groups:
                rows = parquet.read_row_group(group, columns=columns).to_pylist()
                order = list(range(len(rows)))
                rng.shuffle(order)
                for index in order:
                    stats["examined_rows"] += 1
                    row = rows[index]
                    doc = row["text"]
                    if not isinstance(doc, str) or not doc:
                        stats["skipped_empty"] += 1
                        continue
                    stats["whitespace_only_document"] += doc.isspace()
                    source = row.get("source_id") or _fallback_source(path)
                    domain = row.get("domain") or "unlabeled"
                    label = source if quota_field == "source_id" else domain
                    if budgets is not None and (label not in budgets or stats["by_quota"][label] >= budgets[label]):
                        continue
                    remaining = max_chars - stats["characters"]
                    if budgets is not None:
                        remaining = min(remaining, budgets[label] - stats["by_quota"][label])
                    # Choose the offset only after all quotas constrain the final window.
                    width = min(len(doc), doc_cap, remaining)
                    if width <= 0:
                        continue
                    if width < len(doc):
                        offset = rng.randrange(len(doc) - width + 1)
                        doc = doc[offset:offset + width]
                    _record_window(stats, doc, row.get("language"), source, domain)
                    if budgets is not None:
                        stats["by_quota"][label] += len(doc)
                    yield doc
                    if stats["characters"] >= max_chars:
                        return


def _record_window(stats, doc, language, source, domain):
    content = doc.encode("utf-8")
    chars = len(doc)
    stats["stream_digest"].update(len(content).to_bytes(8, "big"))
    stats["stream_digest"].update(content)
    stats["characters"] += chars
    stats["utf8_bytes"] += len(content)
    stats["documents"] += 1
    han = HAN_CHARACTER.findall(doc)
    stats["han_characters"] += len(han)
    stats["han_unique"].update(han)
    stats["whitespace_only_window"] += doc.isspace()
    stats["by_source"][source] += chars
    stats["by_domain"][domain] += chars
    stats["selected_length_groups"][LENGTH_LABELS[bisect_right(LENGTH_CUTOFFS, chars)]] += 1
    label = language.strip() if isinstance(language, str) else ""
    stats["by_language"][label or "unlabeled"] += chars
    if not label or label == "unlabeled":
        started = time.perf_counter()
        for char, count in Counter(doc).items():
            stats["unlabeled_unicode_categories"][unicodedata.category(char)] += count
        stats["unicode_analysis_seconds"] += time.perf_counter() - started


def _sampled_report(stats):
    report = {name: stats[name] for name in (
        "characters", "documents", "utf8_bytes", "examined_rows", "skipped_empty",
        "whitespace_only_document", "whitespace_only_window", "unicode_analysis_seconds",
    )}
    total = stats["characters"]
    shares = {}
    for name in ("by_source", "by_domain", "by_quota", "by_language"):
        report[name] = dict(stats[name])
        shares[name] = {label: count / total for label, count in stats[name].items()} if total else {}
    report["character_shares"] = shares
    report["unlabeled_character_share"] = shares["by_language"].get("unlabeled", 0.0)
    report["unlabeled_unicode_categories"] = dict(stats["unlabeled_unicode_categories"])
    report["selected_length_groups"] = {label: stats["selected_length_groups"][label] for label in LENGTH_LABELS}
    report["han_characters"] = stats["han_characters"]
    report["distinct_han_characters"] = len(stats["han_unique"])
    return report


def vocabulary_diagnostics(tokenizer, sampled, han_unique, target_vocab_size):
    """Report byte-token coverage and a small-corpus warning without altering training."""
    specials = {tokenizer.encode_special(name) for name in tokenizer.get_special_tokens()}
    lengths = Counter()
    incomplete = 0
    ordinary = 0
    for token_id in range(tokenizer.get_vocab_size()):
        if token_id in specials:
            continue
        ordinary += 1
        raw = tokenizer.decode_single_token_bytes(token_id)
        lengths[TOKEN_BYTE_LABELS[bisect_right(TOKEN_BYTE_CUTOFFS, len(raw))]] += 1
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            incomplete += 1
    covered = sum(len(tokenizer.encode(char)) == 1 for char in han_unique)
    return {
        "target_vocab_size": target_vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "incomplete_utf8_tokens": incomplete,
        "incomplete_utf8_fraction": incomplete / ordinary if ordinary else 0,
        "token_byte_lengths": {label: lengths[label] for label in TOKEN_BYTE_LABELS},
        "han_single_token_characters": covered,
        "han_single_token_coverage": covered / len(han_unique) if han_unique else None,
        "small_corpus_large_vocab_warning": sampled["characters"] < target_vocab_size * 4,
    }


def _require_nonempty_sample(sampled):
    if (not isinstance(sampled, dict) or any(
            type(sampled.get(name)) is not int or sampled[name] <= 0
            for name in ("documents", "characters", "utf8_bytes"))):
        raise ValueError("Tokenizer training requires nonempty sampled text; "
                         "no eligible documents or characters were sampled")


def _matching_manifest(directory, policy, identity):
    try:
        manifest = read_tokenizer_manifest(directory)
    except FileNotFoundError as error:
        raise ValueError(f"Tokenizer directory already exists without a reusable matching manifest: {directory}") from error
    recorded_policy = manifest.get("sampling_policy")
    # Compare older manifests by their actual token layout while verifying the original hash.
    if not isinstance(recorded_policy, dict):
        raise ValueError(f"Invalid tokenizer sampling policy: {directory}")
    expected_policy = dict(policy)
    comparable_policy = dict(recorded_policy)
    if "tokenizer_behavior" not in recorded_policy:
        expected_policy.pop("tokenizer_behavior")
    legacy_field = "special_token_registry_version"
    if legacy_field in comparable_policy and "appended_special_tokens" not in comparable_policy:
        comparable_policy["appended_special_tokens"] = list(
            legacy_special_token_layout(comparable_policy.pop(legacy_field))
        )
    expected_identity = identity if recorded_policy == policy else canonical_sha256(recorded_policy)
    if (manifest.get("schema_version") != MANIFEST_VERSION
            or manifest.get("identity_sha256") != expected_identity or comparable_policy != expected_policy):
        raise ValueError(f"Tokenizer directory belongs to different source or settings: {directory}; use a new --output-dir")
    if manifest.get("encoding_versions") != {
        name: policy[name] for name in ("rustbpe", "tiktoken") if name in policy
    }:
        raise ValueError("Tokenizer manifest encoding versions disagree with the sampling identity")
    _require_nonempty_sample(manifest.get("sampled"))
    stream_sha = manifest.get("sampled_text_stream_sha256")
    if (not isinstance(stream_sha, str) or len(stream_sha) != 64
            or any(char not in "0123456789abcdef" for char in stream_sha)):
        raise ValueError("Tokenizer manifest is missing a valid sampled text stream digest")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != set(TOKENIZER_OUTPUTS):
        raise ValueError("Tokenizer manifest is missing canonical output records")
    for name in TOKENIZER_OUTPUTS:
        if file_record(directory / name) != outputs[name]:
            raise ValueError(f"Tokenizer output no longer matches its manifest: {directory / name}")
    tokenizer = RustBPETokenizer.from_directory(directory)
    if (hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest() != manifest.get("tokenizer_snapshot_sha256")
            or tokenizer.get_vocab_size() != manifest.get("actual_vocab_size")):
        raise ValueError("Tokenizer snapshot no longer matches its training manifest")
    return manifest


def run_post_training_evaluation(stage, directory, snapshot_sha256):
    from eval.tok_benchmark import main as benchmark
    from eval.tok_eval import main as evaluate

    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_tokenizer.py",
         "tests/test_tokenizer_lifecycle.py", "tests/test_bench_tokenizer_zh_modes.py"],
        cwd=REPO_ROOT,
        check=True,
    )
    artifact = ["--tokenizer-dir", str(stage), "--tokenizer-sha256", snapshot_sha256]
    benchmark_path, evaluation_path = (stage / name for name in EVALUATION_REPORTS)
    benchmark([*artifact, "--output", str(benchmark_path)])
    evaluate([*artifact, "--only-ours", "--splits", "--output", str(evaluation_path)])

    # Record the published location rather than the temporary directory used for evaluation.
    performance = json.loads(benchmark_path.read_text(encoding="utf-8"))
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    for metadata in (performance["tokenizer"], evaluation["tokenizers"]["ours"]):
        metadata["tokenizer_dir"] = str(directory)
        metadata["tokenizer_snapshot"] = str(directory / TOKENIZER_SNAPSHOT_FILENAME)
    for path, report in ((benchmark_path, performance), (evaluation_path, evaluation)):
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_path_argument(parser)
    parser.add_argument("--config", type=Path, help="YAML run configuration containing a tokenizer mapping")
    parser.add_argument("--auxiliary-dictionary", action=argparse.BooleanOptionalAction,
                        help="Use the bundled auxiliary corpus (enabled by default)")
    parser.add_argument("--auxiliary-two-character-words", action=argparse.BooleanOptionalAction,
                        help="Include the Jieba double-character word list (disabled by default)")
    parser.add_argument("--dictionary-char-budget", type=int,
                        help="Maximum auxiliary characters, also capped at 1%% of sampled corpus characters")
    parser.add_argument("--dataset-root-id", action="append",
                        help="Portable logical root ID, repeated in --dataset-path order")
    parser.add_argument("--max-chars", type=int,
                        help=f"Maximum training characters (default: {TokenizerTrainingConfig.max_chars:,})")
    parser.add_argument("--doc-cap", type=int,
                        help=f"Maximum characters per document (default: {TokenizerTrainingConfig.doc_cap:,})")
    parser.add_argument("--vocab-size", type=int,
                        help=f"Vocabulary size (default: {TokenizerTrainingConfig.vocab_size:,})")
    parser.add_argument("--chat-tokens", action="store_true", help="Reserve markers for the extended chat protocol")
    parser.add_argument("--instruction-tokens", action="store_true",
                        help="Reserve two logical IDs for ISN in a new tokenizer")
    parser.add_argument("--multimodal-tokens", action="store_true",
                        help="Reserve seven vision and audio markers in a new tokenizer")
    parser.add_argument("--mode", choices=TOKENIZER_MODES,
                        help=f"Tokenizer mode (default: {TokenizerTrainingConfig.mode})")
    parser.add_argument("--seed", type=int,
                        help=f"Seed for shuffling and choosing document windows (default: {TokenizerTrainingConfig.seed})")
    parser.add_argument("--quota-field", choices=("source_id", "domain"), help="Stratify sampled characters by this column")
    parser.add_argument("--quotas-json", type=Path, help="JSON label-to-fraction map for --quota-field")
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="Skip post-training regression tests and evaluation reports")
    parser.add_argument("--sample-xlsx-reference", type=Path,
                        help="Run the 1,000-row MiniMind Excel comparison after training")
    parser.add_argument("--output-dir", type=Path, help="Tokenizer directory (default: NANOCHAT_TOKENIZER_DIR or NANOCHAT_BASE_DIR/tokenizer)")
    parser.add_argument("--data-isolation-report", type=Path, help="Require a byte-bound Train admission proof")
    parser.add_argument("--retrain", action="store_true", help="Require a new --output-dir")
    parser.add_argument("--verify-sampled-stream", action="store_true",
                        help="Replay the sampler on a reusable tokenizer and verify its recorded input stream")
    args = parser.parse_args(argv)
    try:
        yaml_settings = read_tokenizer_config(args.config) if args.config else {}
        configured = TokenizerTrainingConfig.from_mapping(yaml_settings)
        values = {name: getattr(args, name) if getattr(args, name) is not None else getattr(configured, name)
                  for name in ("vocab_size", "max_chars", "doc_cap", "seed",
                               "auxiliary_dictionary", "auxiliary_two_character_words", "dictionary_char_budget")}
        config = TokenizerTrainingConfig(mode=args.mode or configured.mode, **values)
        reserved_count = (len(ISN_TOKENS) if args.instruction_tokens else 0)
        reserved_count += len(MULTIMODAL_TOKENS) if args.multimodal_tokens else 0
        reserved_count += len(CHAT_TOKENS) if args.chat_tokens else 0
        min_vocab_size = _BYTE_VOCAB_SIZE + len(SPECIAL_TOKENS) + reserved_count
        if config.vocab_size < min_vocab_size:
            raise ValueError(f"Tokenizer vocabulary size must be at least {min_vocab_size} with the selected markers")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    vars(args).update(vars(config))
    if (args.quota_field is None) != (args.quotas_json is None):
        parser.error("--quota-field and --quotas-json must be supplied together")
    if args.retrain and args.output_dir is None:
        parser.error("--retrain requires a new --output-dir")
    if args.retrain and args.verify_sampled_stream:
        parser.error("--retrain and --verify-sampled-stream cannot be used together")
    if args.sample_xlsx_reference and len(args.dataset_path or []) != 1:
        parser.error("--sample-xlsx-reference requires one MiniMind Parquet dataset path")
    if os.getenv("NANOCHAT_STRICT_DATA_ISOLATION") == "1" and not args.data_isolation_report:
        parser.error("Strict tokenizer training requires --data-isolation-report")

    directory = get_tokenizer_dir(args.output_dir)
    print(f"max_chars: {args.max_chars:,}")
    print(f"doc_cap: {args.doc_cap:,}")
    print(f"vocab_size: {args.vocab_size:,}")
    try:
        result = _train_or_reuse(args, directory, reserved_count=reserved_count)
        if result == 0 and args.sample_xlsx_reference:
            from scripts.export_tokenizer_sample_xlsx import export_sample

            report = directory / "sample_xlsx"
            if not report.exists():
                export_sample(Path(args.dataset_path[0]), directory, args.sample_xlsx_reference, report)
        return result
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


def _train_or_reuse(args, directory, *, reserved_count):
    paths, stamps, input_identity = sampling_inputs(args.dataset_path, args.dataset_root_id)
    admission = None
    if args.data_isolation_report:
        from nanochat.dataset_isolation import audit_split_isolation
        from nanochat.lifecycle_isolation import bind_report

        admission = bind_report(args.data_isolation_report, audit_split_isolation(args.dataset_path, check_text=False))
        admitted_paths = {Path(row["path"]).resolve() for row in admission["train_shards"]}
        if len(paths) != len(admitted_paths) or {path.resolve() for path in paths} != admitted_paths:
            raise ValueError("Tokenizer input shards differ from the admitted Train partition")
        _check_shard_stamps(paths, stamps)
    budgets = quota_budgets(args.quotas_json, args.max_chars)
    encoding_versions = {name: version(name) for name in ("rustbpe", "tiktoken")}
    categories, dictionary_policy = {}, {}
    if args.auxiliary_dictionary:
        categories, files = load_dictionary(include_two_character_words=args.auxiliary_two_character_words)
        dictionary_policy = {
            "files": files,
            "character_budget": args.dictionary_char_budget,
            "max_characters_per_corpus_character": 1 / MAX_CORPUS_SHARE_DENOMINATOR,
            "sampling": "ordered_unique_entries_once",
        }
    policy = {
        "sampling_policy_version": SAMPLING_POLICY_VERSION,
        **input_identity,
        **({"auxiliary_dictionary": dictionary_policy} if dictionary_policy else {}),
        **({"data_isolation": admission} if admission is not None else {}),
        "max_chars": args.max_chars, "doc_cap": args.doc_cap, "seed": args.seed,
        "quota_field": args.quota_field, "quota_budgets": budgets,
        "vocab_size": args.vocab_size, "pattern": SPLIT_PATTERN,
        "tokenizer_behavior": tokenizer_behavior(args.mode),
        "appended_special_tokens": [
            *(ISN_TOKENS if args.instruction_tokens else ()),
            *(MULTIMODAL_TOKENS if args.multimodal_tokens else ()),
            *(CHAT_TOKENS if args.chat_tokens else ()),
        ],
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(), "pyarrow": version("pyarrow"),
        **encoding_versions,
    }
    identity = canonical_sha256(policy)
    stats = sample_stats()
    texts = text_iterator(paths, budgets, stats, seed=args.seed, doc_cap=args.doc_cap,
                          max_chars=args.max_chars, quota_field=args.quota_field)

    if directory.exists():
        if args.retrain:
            raise ValueError(f"--retrain requires a new --output-dir: {directory}")
        manifest = _matching_manifest(directory, policy, identity)
        if args.verify_sampled_stream:
            for _ in texts:
                pass
            recorded = manifest.get("sampled")
            if (stats["stream_digest"].hexdigest() != manifest["sampled_text_stream_sha256"]
                    or not isinstance(recorded, dict)
                    or any(recorded.get(key) != stats[key] for key in ("characters", "documents", "utf8_bytes"))):
                raise ValueError("Replayed tokenizer sample stream differs from the training manifest")
        _check_sampling_inventory(args.dataset_path, paths, stamps)
        tokenizer = RustBPETokenizer.from_directory(directory)
        print(json.dumps({"status": "reused", "directory": str(directory), "identity_sha256": manifest["identity_sha256"],
                          "sampled_stream_verified": args.verify_sampled_stream, **tokenizer_artifact_info(tokenizer)}))
        return 0
    if args.verify_sampled_stream:
        raise ValueError("--verify-sampled-stream requires an existing reusable tokenizer directory")

    started = time.perf_counter()
    first_text = next(texts, None)
    _check_shard_stamps(paths, stamps)
    _require_nonempty_sample(stats)
    # Keep the first sampled window in the same stream without scanning or
    # tokenizing the corpus again just to reject empty training data.
    supplemental = []

    def auxiliary_texts():
        unique_entries = dict.fromkeys(chain.from_iterable(categories.values()))
        supplemental.extend(dictionary_supplement(unique_entries, stats["characters"], args.dictionary_char_budget))
        yield from supplemental

    tokenizer = RustBPETokenizer.train_from_iterator(chain((first_text,), texts, auxiliary_texts()),
                                                     args.vocab_size - reserved_count,
                                                     mode=args.mode)
    if args.instruction_tokens:
        tokenizer = tokenizer.with_instruction_tokens()
    if args.multimodal_tokens:
        tokenizer = tokenizer.with_multimodal_tokens()
    if args.chat_tokens:
        tokenizer = tokenizer.with_chat_tokens()
    train_time = time.perf_counter() - started
    print(f"Training time: {train_time:.2f}s")
    _check_sampling_inventory(args.dataset_path, paths, stamps)
    if admission is not None and bind_report(
        args.data_isolation_report, audit_split_isolation(args.dataset_path, check_text=False)
    ) != admission:
        raise ValueError("Tokenizer admission changed during fitting")
    if budgets is not None:
        shortfalls = {label: budget - stats["by_quota"][label] for label, budget in budgets.items()
                      if stats["by_quota"][label] < budget}
        if shortfalls:
            raise ValueError(f"Insufficient eligible text to meet tokenizer quotas: {shortfalls}")

    test_text = "Hello world! Numbers: 123, 4567, 89. Contractions: I'm, you're, it's. Unicode: 你好世界 🌍"
    if tokenizer.decode(tokenizer.encode(test_text)) != test_text:
        raise ValueError("Trained tokenizer failed its round-trip check")
    sampled = _sampled_report(stats)
    diagnostics = vocabulary_diagnostics(tokenizer, sampled, stats["han_unique"], args.vocab_size)
    if categories:
        coverage = dictionary_coverage(categories, tokenizer.encode, tokenizer.decode)
        if any(row["roundtrip_errors"] for row in coverage.values()):
            raise ValueError("Trained tokenizer failed an auxiliary dictionary round-trip check")
        characters = sum(map(len, supplemental))
        diagnostics["auxiliary_dictionary"] = {
            "sampled_entries": len(supplemental),
            "sampled_characters": characters,
            "characters_per_corpus_character": characters / stats["characters"],
            "coverage": coverage,
        }
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    archive = None
    try:
        tokenizer.save(stage)
        with (stage / "token_bytes.pt").open("wb") as stream:
            torch.save(get_token_bytes(tokenizer=tokenizer), stream)
        outputs = {name: file_record(stage / name) for name in TOKENIZER_OUTPUTS}
        manifest = {
            "schema_version": MANIFEST_VERSION,
            "identity_sha256": identity,
            "sampling_policy": policy,
            "sampled_text_stream_sha256": stats["stream_digest"].hexdigest(),
            "actual_vocab_size": tokenizer.get_vocab_size(),
            "encoding_versions": encoding_versions,
            "tokenizer_snapshot_sha256": outputs[TOKENIZER_SNAPSHOT_FILENAME]["sha256"],
            "outputs": outputs,
            "sampled": sampled,
            "vocabulary_diagnostics": diagnostics,
            "training_seconds": train_time,
        }
        (stage / "training_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        RustBPETokenizer.from_directory(stage)
        if not args.skip_evaluation:
            run_post_training_evaluation(stage, directory, manifest["tokenizer_snapshot_sha256"])
            archive_root = REPO_ROOT / EVALUATION_ARCHIVE
            archive_root.mkdir(parents=True, exist_ok=True)
            archive = Path(tempfile.mkdtemp(prefix=f"{identity[:12]}-", dir=archive_root))
            for name in ("training_manifest.json", *EVALUATION_REPORTS):
                shutil.copyfile(stage / name, archive / name)
        if directory.exists():
            raise FileExistsError(directory)
        os.rename(stage, directory)
    except BaseException:
        shutil.rmtree(stage)
        if archive is not None:
            shutil.rmtree(archive)
        raise
    tokenizer = RustBPETokenizer.from_directory(directory)
    print(json.dumps({"status": "trained", "directory": str(directory), "identity_sha256": identity,
                      "sampled": sampled, "vocabulary_diagnostics": diagnostics,
                      "evaluation_archive": archive.relative_to(REPO_ROOT).as_posix() if archive else None,
                      **tokenizer_artifact_info(tokenizer)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
