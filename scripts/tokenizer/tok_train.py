"""
自己实现的 BPE 分词器库来训练一个 tokenizer（分词器）。
训练方式/分词风格参照 QWEN3 的 tokenizer 思路（比如基于 BPE 的子词切分策略）。
"""

import argparse
import errno
import glob
import json
import logging
import math
import os
import random
import shutil
import tempfile
import time
from collections import OrderedDict
from contextlib import ExitStack, closing
from fractions import Fraction
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow.types import is_dictionary

from nanochat.fingerprints import (
    require_unchanged_file_snapshot,
    stable_file_snapshot,
    strict_json_loads,
)
from nanochat.runtime.paths import get_base_dir
from nanochat.tokenizer.text import tokenizer_document_window
from nanochat.tokenizer.tokenizer import (
    QWEN3_PRETOKENIZER,
    SUPPORTED_PRETOKENIZERS,
    TOKEN_BYTES_FILE,
    RustBPETokenizer,
    load_tokenizer_from_dir,
    require_tokenizer_type,
    tokenizer_slot,
    validate_token_bytes,
    write_token_bytes_file,
)
from scripts.tokenizer.tok_train_validation import (
    native_training_memory_limit,
    tokenizer_training_resource_preflight,
    validate_args,
)
from tasks.p0_contract import load_verified_data_audit_snapshot

CORPUS_MANIFEST_SCHEMA = "chat.corpus_manifest.v1"
GIB = 1024**3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=2_000_000_000,
        help="Maximum characters to train on (default: 2B)",
    )
    parser.add_argument(
        "--doc-cap",
        type=int,
        default=10_000,
        help="Maximum characters per document (default: 10,000)",
    )
    parser.add_argument("--sampling-seed", type=int, default=42, help="Seed for corpus sampling.")
    parser.add_argument(
        "--native-buffer-size",
        type=int,
        default=2048,
        help=(
            "Documents transferred to RustBPE per ingestion batch. Larger "
            "batches reduce Python/Rust handoffs but may increase reduction "
            "cost; 2048 remains the measured local default."
        ),
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        required=True,
        help=(
            "Final vocabulary size including added tokens. This must be chosen "
            "explicitly."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="ClimbMix-layout parquet directory to train from",
    )
    parser.add_argument(
        "--corpus-manifest",
        required=True,
        help="JSON manifest with schema chat.corpus_manifest.v1 declaring path, weight, and domain for every corpus slice.",
    )
    parser.add_argument(
        "--data-audit-report",
        action="append",
        default=[],
        help=(
            "Tokenizer-independent full pretrain_data_audit v3 report. Repeat "
            "for multi-root corpora; together they must authenticate every "
            "Parquet file selected by --corpus-manifest."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate manifest, paths, schema, and budgets without training",
    )
    parser.add_argument(
        "--allow-unverified-data-for-dry-run",
        action="store_true",
        help=(
            "Allow only --dry-run diagnostics without --data-audit-report; "
            "never permits tokenizer training."
        ),
    )
    parser.add_argument(
        "--allow-unaudited-data",
        action="store_true",
        help=(
            "Explicit diagnostic override permitting tokenizer training without "
            "authenticated data-audit reports. The resulting tokenizer records "
            "that its training corpus was unaudited."
        ),
    )
    parser.add_argument(
        "--memory-preflight-gib",
        type=float,
        default=None,
        help=(
            "Estimated RAM budget for Parquet input and RustBPE. The container limit "
            "still applies with 0, which disables the host RAM budget."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help=(
            "Tokenizer artifact directory. A new training run replaces this directory; "
            "a relative path resolves from cwd. "
            "Default: tokenizer or tokenizer_word under NANOCHAT_BASE_DIR."
        ),
    )
    parser.add_argument(
        "--tokenizer-type", choices=("bpe", "word"),
        default=os.environ.get("NANOCHAT_TOKENIZER_TYPE") or "bpe",
        help="Use Qwen3 regex BPE or the experimental Han-character/Latin-word tokenizer.",
    )
    parser.add_argument(
        "--pretokenizer",
        choices=sorted(SUPPORTED_PRETOKENIZERS),
        default=QWEN3_PRETOKENIZER,
        help=(
            "Pretokenizer applied before BPE rank training. The default is "
            f"{QWEN3_PRETOKENIZER!r} (Qwen3 regex only)."
        ),
    )
    args = parser.parse_args(argv)
    if args.tokenizer_type not in {"bpe", "word"}:
        parser.error("--tokenizer-type must be bpe or word")
    if not args.data_dir:
        parser.error("--data-dir must be non-empty")
    if args.allow_unverified_data_for_dry_run and not args.dry_run:
        parser.error("--allow-unverified-data-for-dry-run requires --dry-run")
    if args.allow_unaudited_data and args.data_audit_report:
        parser.error("--allow-unaudited-data conflicts with --data-audit-report")
    if (
        not args.data_audit_report
        and not args.allow_unverified_data_for_dry_run
        and not args.allow_unaudited_data
    ):
        parser.error(
            "at least one --data-audit-report is required; diagnostic bypass "
            "requires --allow-unaudited-data or "
            "--dry-run --allow-unverified-data-for-dry-run"
        )
    return args


def format_gib(byte_count):
    return f"{byte_count / GIB:.2f} GiB"


def _resolve_manifest_glob(raw_pattern, *, data_root):
    if not isinstance(raw_pattern, str) or not raw_pattern:
        raise ValueError("corpus manifest path must be a non-empty string")
    pattern = os.path.expanduser(raw_pattern)
    if not os.path.isabs(pattern):
        pattern = os.path.join(data_root, pattern)
    paths = sorted(
        os.path.realpath(path)
        for path in glob.glob(pattern, recursive=True)
        if path.endswith(".parquet")
    )
    if not paths:
        raise FileNotFoundError(f"corpus manifest path matched no parquet files: {raw_pattern!r}")
    if len(set(paths)) != len(paths):
        raise ValueError(f"corpus manifest path produced duplicate files: {raw_pattern!r}")
    for path in paths:
        if not os.path.isfile(path):
            raise ValueError(f"corpus manifest matched a non-file Parquet path: {path}")
    return paths


def _allocate_char_budgets(max_chars, weights):
    # Exact arithmetic prevents overflow and lost characters for large budgets.
    exact_weights = [Fraction(weight) for weight in weights]
    total_weight = sum(exact_weights)
    raw = [max_chars * weight / total_weight for weight in exact_weights]
    budgets = [int(value) for value in raw]
    remaining = max_chars - sum(budgets)
    order = sorted(
        range(len(raw)),
        key=lambda index: (raw[index] - budgets[index], weights[index], -index),
        reverse=True,
    )
    for index in order[:remaining]:
        budgets[index] += 1
    return budgets


def load_corpus_manifest(manifest_path, *, data_dir, max_chars):
    path = os.path.realpath(os.path.expanduser(os.fspath(manifest_path)))
    payload, identity = stable_file_snapshot(path)
    manifest = strict_json_loads(payload, source=path)
    if not isinstance(manifest, dict):
        raise ValueError(f"{path} must contain a JSON object")
    if manifest.get("schema") != CORPUS_MANIFEST_SCHEMA:
        raise ValueError(f"{path} schema must be {CORPUS_MANIFEST_SCHEMA!r}")
    datasets = manifest.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"{path} must contain a non-empty datasets list")
    data_root = os.path.realpath(os.path.expanduser(os.fspath(data_dir)))
    weights = []
    resolved = []
    seen_names = set()
    seen_paths = set()
    for index, item in enumerate(datasets):
        if not isinstance(item, dict):
            raise ValueError(f"{path} datasets[{index}] must be an object")
        name = item.get("name")
        domain = item.get("domain")
        weight = item.get("weight")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path} datasets[{index}].name must be a non-empty string")
        if name in seen_names:
            raise ValueError(f"{path} duplicate dataset name: {name!r}")
        seen_names.add(name)
        if not isinstance(domain, str) or not domain:
            raise ValueError(f"{path} datasets[{index}].domain must be a non-empty string")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not weight > 0
            or not math.isfinite(float(weight))
        ):
            raise ValueError(f"{path} datasets[{index}].weight must be a positive finite number")
        paths = _resolve_manifest_glob(item.get("path"), data_root=data_root)
        overlap = seen_paths & set(paths)
        if overlap:
            raise ValueError(
                f"{path} datasets[{index}] repeats parquet files: {sorted(overlap)[:3]}"
            )
        seen_paths.update(paths)
        min_chars = item.get("min_chars", 1)
        min_docs = item.get("min_docs", 1)
        if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 0:
            raise ValueError(f"{path} datasets[{index}].min_chars must be a non-negative integer")
        if isinstance(min_docs, bool) or not isinstance(min_docs, int) or min_docs < 0:
            raise ValueError(f"{path} datasets[{index}].min_docs must be a non-negative integer")
        weights.append(float(weight))
        resolved.append(
            {
                "name": name,
                "domain": domain,
                "weight": float(weight),
                "path_pattern": item["path"],
                "paths": paths,
                "min_chars": min_chars,
                "min_docs": min_docs,
            }
        )
    budgets = _allocate_char_budgets(max_chars, weights)
    for item, budget in zip(resolved, budgets, strict=True):
        item["char_budget"] = budget
    require_unchanged_file_snapshot(path, identity)
    return {
        "path": path,
        "identity": identity,
        "data_root": data_root,
        "datasets": resolved,
    }


def load_tokenizer_training_audits(report_paths, corpus_manifest):
    """Require full authenticated audit coverage for every selected parquet."""
    selected_paths = {
        Path(path).resolve() for dataset in corpus_manifest["datasets"] for path in dataset["paths"]
    }
    authenticated_paths = {}
    audit_records = []
    seen_reports = set()
    for raw_path in report_paths:
        report_path = Path(raw_path).expanduser().resolve()
        if report_path in seen_reports:
            raise ValueError(f"data audit report is repeated: {report_path}")
        seen_reports.add(report_path)
        payload, identity = load_verified_data_audit_snapshot(
            report_path,
            require_p0=False,
        )
        if payload.get("tokenizer_training_eligible") is not True:
            raise ValueError(f"{report_path}: audit is not tokenizer-training eligible")
        if payload.get("full_audit_evidence_verified") is not True:
            raise ValueError(f"{report_path}: audit lacks full-scan evidence")
        if payload.get("benchmark_contamination_checked") is not True:
            raise ValueError(f"{report_path}: audit lacks benchmark contamination evidence")
        data_root = Path(payload["data_dir"]).resolve()
        for entry in payload["data_fingerprint_files"]:
            candidate = (data_root / entry["relative_path"]).resolve()
            try:
                candidate.relative_to(data_root)
            except ValueError as exc:
                raise ValueError(
                    f"{report_path}: audited parquet escapes data_dir: {candidate}"
                ) from exc
            if candidate in authenticated_paths:
                raise ValueError(
                    f"Parquet file is authenticated by multiple audit reports: {candidate}"
                )
            authenticated_paths[candidate] = {
                "report": str(report_path),
                "split": entry["split"],
                "sha256": entry["sha256"],
            }
        audit_records.append(
            {
                "path": str(report_path),
                "payload": payload,
                "identity": identity,
            }
        )

    uncovered = sorted(str(path) for path in selected_paths - set(authenticated_paths))
    if uncovered:
        raise ValueError(
            "corpus manifest selects Parquet files absent from full audit evidence: "
            + ", ".join(uncovered[:5])
        )
    validation_inputs = sorted(
        str(path) for path in selected_paths if authenticated_paths[path]["split"] != "train"
    )
    if validation_inputs:
        raise ValueError(
            "tokenizer training corpus must not include validation shards: "
            + ", ".join(validation_inputs[:5])
        )
    return audit_records


def require_tokenizer_training_audits_unchanged(audit_records):
    """Re-run live evidence checks before publishing trained tokenizer bytes."""
    for record in audit_records:
        payload, identity = load_verified_data_audit_snapshot(
            record["path"],
            require_p0=False,
        )
        if payload != record["payload"] or identity != record["identity"]:
            raise RuntimeError(f"tokenizer data audit changed during training: {record['path']}")


def validate_training_parquet_schema(parquet_paths):
    if not parquet_paths:
        raise RuntimeError("Tokenizer training requires at least one training parquet file")
    for path in parquet_paths:
        with pq.ParquetFile(path) as parquet:
            schema_names = set(parquet.schema_arrow.names)
        if "text" not in schema_names:
            raise ValueError(f"{path} must contain a 'text' column, got {sorted(schema_names)}")


def _iter_parquet_text_batches(parquet, path, row_group, memory_limit_bytes, *, retain_group):
    group = parquet.metadata.row_group(row_group)
    # Reserve decoder space before reading, even for a highly compressed chunk.
    decoder_bytes = sum(
        column.total_uncompressed_size + column.total_compressed_size
        for column in (group.column(index) for index in range(group.num_columns))
        if column.path_in_schema == "text"
    )

    def check_limit(estimated_bytes):
        if memory_limit_bytes is not None and estimated_bytes > memory_limit_bytes:
            raise MemoryError(
                f"{path} row_group={row_group}: estimated Parquet text memory "
                f"{estimated_bytes:,} bytes exceeds the corpus input budget "
                f"{memory_limit_bytes:,} bytes"
            )

    # Include Python string headers and list slots before accumulating the group.
    retained_bytes = 96 * group.num_rows if retain_group else 0
    check_limit(decoder_bytes + retained_bytes)
    for batch in parquet.iter_batches(
        batch_size=64, row_groups=[row_group], columns=["text"], use_threads=False
    ):
        column = batch.column(0)
        if memory_limit_bytes is None:
            yield column.to_pylist()
            continue
        batch_overhead = 0 if retain_group else 96 * len(column)
        # Python Unicode can use up to four bytes per character. Check before
        # converting the batch, including expansion of dictionary-encoded text.
        if is_dictionary(column.type):
            # binary_length and take produce 32- or 64-bit lengths and may
            # allocate validity bitmaps. Budget both arrays before computing them.
            check_limit(
                decoder_bytes + retained_bytes + batch_overhead + column.nbytes
                + 9 * (len(column.dictionary) + len(column))
            )
            lengths = pc.binary_length(column.dictionary)
            utf8_bytes = pc.sum(pc.take(lengths, column.indices)).as_py() or 0
            arrow_bytes = column.nbytes + lengths.nbytes
            del lengths
        else:
            utf8_bytes = column.nbytes
            arrow_bytes = column.nbytes
        python_bytes = 4 * utf8_bytes
        check_limit(decoder_bytes + retained_bytes + batch_overhead + arrow_bytes + python_bytes)
        yield column.to_pylist()
        if retain_group:
            retained_bytes += python_bytes
        del column, batch


def _read_parquet_text_group(parquet, path, row_group, memory_limit_bytes):
    if memory_limit_bytes is None:
        return parquet.read_row_group(row_group, columns=["text"]).column("text").to_pylist()
    texts = []
    for batch in _iter_parquet_text_batches(
        parquet, path, row_group, memory_limit_bytes, retain_group=True
    ):
        texts.extend(batch)
        del batch
    return texts


def _read_parquet_probe(path, *, doc_cap, min_docs, min_chars, memory_limit_bytes=None):
    if min_docs <= 0 and min_chars <= 0:
        return 0, 0
    docs = 0
    chars = 0
    with pq.ParquetFile(
        path, read_dictionary=["text"] if memory_limit_bytes is not None else None
    ) as parquet:
        for row_group in range(parquet.num_row_groups):
            for texts in _iter_parquet_text_batches(
                parquet, path, row_group, memory_limit_bytes, retain_group=False
            ):
                for text in texts:
                    if not isinstance(text, str):
                        raise ValueError(f"{path} row_group={row_group} contains non-string text")
                    if not text.strip():
                        continue
                    window = tokenizer_document_window(text, doc_cap)
                    if not window:
                        continue
                    docs += 1
                    chars += len(window)
                    if docs >= min_docs and chars >= min_chars:
                        return docs, chars
                del texts
                text = None
    return docs, chars


def dry_run_corpus_manifest(
    manifest, *, doc_cap, require_char_budgets=False, memory_limit_bytes=None
):
    total_files = 0
    total_budget = 0
    dataset_summaries = []
    for dataset in manifest["datasets"]:
        validate_training_parquet_schema(dataset["paths"])
        required_chars = dataset["min_chars"]
        if require_char_budgets:
            required_chars = max(required_chars, dataset["char_budget"])
        docs = chars = 0
        for path in dataset["paths"]:
            probe_docs, probe_chars = _read_parquet_probe(
                path,
                doc_cap=doc_cap,
                min_docs=max(0, dataset["min_docs"] - docs),
                min_chars=max(0, required_chars - chars),
                memory_limit_bytes=memory_limit_bytes,
            )
            docs += probe_docs
            chars += probe_chars
            if docs >= dataset["min_docs"] and chars >= required_chars:
                break
        if docs < dataset["min_docs"]:
            raise RuntimeError(
                f"corpus dataset {dataset['name']!r} has too few readable documents: "
                f"{docs} < min_docs {dataset['min_docs']}"
            )
        if chars < required_chars:
            requirement = "--dry-run budget" if require_char_budgets else "min_chars"
            raise RuntimeError(
                f"corpus dataset {dataset['name']!r} has too few readable chars for {requirement}: "
                f"{chars} < {required_chars}"
            )
        dataset_summaries.append(
            {
                "name": dataset["name"],
                "domain": dataset["domain"],
                "docs": docs,
                "chars": chars,
                "char_budget": dataset["char_budget"],
            }
        )
        total_files += len(dataset["paths"])
        total_budget += dataset["char_budget"]
    if total_budget <= 0:
        raise RuntimeError("corpus manifest allocated zero training characters")
    return {
        "datasets": len(manifest["datasets"]),
        "files": total_files,
        "char_budget": total_budget,
        "dataset_summaries": dataset_summaries,
    }


def print_stage(index, total, message):
    print(f"[tok_train][stage {index}/{total}] {message}", flush=True)


def _validate_training_batch(batch):
    if isinstance(batch, str):
        raise ValueError(
            "Tokenizer training batches must be iterables of documents, not a single string"
        )
    if not hasattr(batch, "__iter__"):
        raise ValueError(f"Tokenizer training batch must be iterable, got {type(batch).__name__}")


def iter_shuffled_parquet_batches(parquet_paths, rng, *, memory_limit_bytes=None):
    row_groups = []
    for path in sorted(parquet_paths):
        with pq.ParquetFile(path) as parquet:
            row_groups.extend((path, index) for index in range(parquet.num_row_groups))
    rng.shuffle(row_groups)
    readers = OrderedDict()
    try:
        for path, row_group in row_groups:
            if path in readers:
                readers.move_to_end(path)
            else:
                if len(readers) == 8:
                    readers.popitem(last=False)[1].close()
                readers[path] = pq.ParquetFile(
                    path, read_dictionary=["text"] if memory_limit_bytes is not None else None
                )
            parquet = readers[path]
            texts = _read_parquet_text_group(parquet, path, row_group, memory_limit_bytes)
            for index, text in enumerate(texts):
                if not isinstance(text, str):
                    raise ValueError(
                        f"{path} row_group={row_group} text[{index}] must be str, "
                        f"got {type(text).__name__}"
                    )
            rng.shuffle(texts)
            yield texts
            del texts
    finally:
        with ExitStack() as cleanup:
            for reader in readers.values():
                cleanup.callback(reader.close)


def iter_training_texts(
    batches,
    max_chars,
    doc_cap,
    stats=None,
    *,
    window_rng=None,
):
    """Yield at most ``max_chars`` from normalized, bounded documents."""
    nchars = 0
    ndocs = 0
    source_chars = 0
    source_docs = 0

    def update_stats():
        if stats is not None:
            stats.update(
                {
                    "effective_chars": nchars,
                    "effective_docs": ndocs,
                    "source_chars": source_chars,
                    "source_docs": source_docs,
                }
            )

    if max_chars <= 0:
        update_stats()
        return

    for batch in batches:
        _validate_training_batch(batch)
        for doc in batch:
            if not isinstance(doc, str):
                raise ValueError(
                    f"Tokenizer training documents must be str, got {type(doc).__name__}"
                )
            source_docs += 1
            if not doc.strip():
                update_stats()
                continue
            doc_text = tokenizer_document_window(doc, doc_cap, rng=window_rng)
            source_chars += len(doc_text)
            if not doc_text:
                update_stats()
                continue
            remaining = max_chars - nchars
            accepted = tokenizer_document_window(doc_text, remaining)
            if accepted:
                nchars += len(accepted)
                ndocs += 1
            update_stats()
            if accepted:
                yield accepted
            if nchars >= max_chars:
                return
        del batch
        doc = doc_text = accepted = None

    if ndocs == 0:
        raise RuntimeError(
            "No tokenizer training text was produced. Check parquet files and the text column."
        )
    update_stats()


def iter_manifest_training_texts(
    manifest,
    *,
    doc_cap,
    sampling_seed=42,
    stats=None,
    memory_limit_bytes=None,
):
    aggregate = {
        "effective_chars": 0,
        "effective_docs": 0,
        "source_chars": 0,
        "source_docs": 0,
        "datasets": [],
    }

    rng = random.Random(sampling_seed)
    window_rng = random.Random(f"document_window:{sampling_seed}")
    for dataset in manifest["datasets"]:
        dataset_stats = {}
        batches = iter_shuffled_parquet_batches(
            dataset["paths"], rng, memory_limit_bytes=memory_limit_bytes
        )
        with closing(batches):
            yield from iter_training_texts(
                batches,
                max_chars=dataset["char_budget"],
                doc_cap=doc_cap,
                stats=dataset_stats,
                window_rng=window_rng,
            )
        dataset_report = {
            "name": dataset["name"],
            "domain": dataset["domain"],
            "weight": dataset["weight"],
            "char_budget": dataset["char_budget"],
            **dataset_stats,
        }
        aggregate["datasets"].append(dataset_report)
        for key in ("effective_chars", "effective_docs", "source_chars", "source_docs"):
            aggregate[key] += int(dataset_stats.get(key, 0))
        if dataset_stats.get("effective_chars", 0) < dataset["char_budget"]:
            raise RuntimeError(
                f"Tokenizer corpus dataset {dataset['name']!r} was exhausted before its budget: "
                f"observed {dataset_stats.get('effective_chars', 0):,} < requested {dataset['char_budget']:,}."
            )

    if aggregate["effective_docs"] == 0:
        raise RuntimeError(
            "No tokenizer training text was produced. Check corpus_manifest.json and text columns."
        )
    if stats is not None:
        stats.update(aggregate)


def build_token_bytes(tokenizer):
    """
    Cache a mapping from token id to number of bytes of that token for efficient
    bits-per-byte evaluation. Use raw token bytes because decoding to string
    corrupts tokens that are not valid standalone UTF-8.
    """
    vocab_size = tokenizer.get_vocab_size()
    structural_ids = {
        tokenizer.encode_special(token) for token in tokenizer.get_structural_special_tokens()
    }
    token_bytes = []
    for token_id in range(vocab_size):
        if token_id in structural_ids:
            token_bytes.append(0)  # structural specials are not counted
        else:
            token_bytes.append(len(tokenizer.decode_single_token_bytes(token_id)))
    return token_bytes


def validate_trained_vocab_size(tokenizer, requested_vocab_size):
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != requested_vocab_size:
        raise RuntimeError(
            "Tokenizer training did not reach the requested vocab size: "
            f"requested {requested_vocab_size}, got {actual_vocab_size}. "
            "Use more diverse data, a less restrictive split pattern, or a smaller --vocab-size."
        )


def parquet_file_records(paths, *, data_dir=None, split=None):
    records = []
    data_root = os.path.realpath(data_dir) if data_dir else None
    for path in paths:
        stat = os.stat(path)
        real_path = os.path.realpath(path)
        relative_path = (
            os.path.relpath(real_path, data_root) if data_root else os.path.basename(real_path)
        )
        records.append(
            {
                "path": real_path,
                "relative_path": relative_path,
                "split": split,
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return records


def write_tokenizer_artifacts(
    tokenizer,
    token_bytes,
    tokenizer_dir,
    metadata,
):
    output_dir = os.path.abspath(os.path.expanduser(os.fspath(tokenizer_dir)))
    validate_token_bytes(tokenizer, token_bytes)
    return _write_tokenizer_artifacts(
        tokenizer,
        token_bytes,
        output_dir,
        metadata,
    )


def _fsync_directory(path):
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            if exc.errno not in {errno.EINVAL, errno.ENOTSUP, errno.EBADF}:
                raise
            logging.warning("Directory fsync is unsupported for %s: %s", path, exc)
    finally:
        os.close(descriptor)


def _fsync_tree(root):
    for current_root, _dirs, files in os.walk(root, topdown=False):
        for filename in files:
            path = os.path.join(current_root, filename)
            with open(path, "rb") as handle:
                os.fsync(handle.fileno())
        _fsync_directory(current_root)


def _write_tokenizer_artifacts(
    tokenizer,
    token_bytes,
    output_dir,
    metadata,
):
    parent_dir = os.path.dirname(output_dir)
    os.makedirs(parent_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(
        prefix=f".{os.path.basename(output_dir)}.tmp.{os.getpid()}.",
        dir=parent_dir,
    )
    backup_dir = None
    new_output_installed = False
    committed = False
    rollback_failed = False
    try:
        # The tokenizer owns identity-defining fields. Caller metadata may add
        # provenance, but must never override the runtime tokenizer contract.
        metadata = {**dict(metadata), **tokenizer.core_metadata()}
        metadata.update(
            {
                "created_at_unix": time.time(),
            }
        )
        tokenizer.save_sidecars(staging_dir)
        token_bytes_path = os.path.join(staging_dir, TOKEN_BYTES_FILE)
        write_token_bytes_file(token_bytes_path, token_bytes)
        meta_path = os.path.join(staging_dir, "tokenizer_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                metadata,
                f,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            f.write("\n")

        # Verify all files, including every ordinary token length, before the
        # staging directory replaces the current tokenizer artifact.
        load_tokenizer_from_dir(staging_dir)

        _fsync_tree(staging_dir)
        if os.path.lexists(output_dir):
            if os.path.isfile(os.path.join(output_dir, "tokenizer_meta.json")):
                require_tokenizer_type(output_dir, tokenizer.tokenizer_type)
            backup_path = os.path.join(
                parent_dir,
                f".{os.path.basename(output_dir)}.backup.{os.getpid()}.{time.time_ns()}",
            )
            os.replace(output_dir, backup_path)
            backup_dir = backup_path
        os.replace(staging_dir, output_dir)
        new_output_installed = True
        _fsync_directory(parent_dir)
        committed = True
        staging_dir = None
        if backup_dir is not None:
            try:
                shutil.rmtree(backup_dir)
            except OSError as exc:
                # The new, fully synced artifact is already committed. A stale
                # backup is safer than treating cleanup failure as a failed
                # publish and attempting to resurrect a possibly partial tree.
                logging.warning("Could not remove tokenizer backup %s: %s", backup_dir, exc)
            else:
                backup_dir = None
        print(f"Saved tokenizer artifacts at {output_dir}", flush=True)
        return output_dir
    except BaseException as publish_error:
        if committed:
            raise
        try:
            # A failure after staging_dir was installed (most importantly, a
            # parent-directory fsync failure) must not silently leave the new
            # artifact published or destroy the previous authenticated bundle.
            if new_output_installed and os.path.lexists(output_dir):
                os.replace(output_dir, staging_dir)
                new_output_installed = False
            if backup_dir is not None:
                if os.path.lexists(output_dir):
                    raise RuntimeError(
                        "cannot restore tokenizer backup because output path is still occupied"
                    )
                os.replace(backup_dir, output_dir)
                backup_dir = None
        except BaseException as rollback_error:
            rollback_failed = True
            raise RuntimeError(
                "Tokenizer artifact publish and rollback both failed; recovery material was "
                f"retained at staging={staging_dir!r}, backup={backup_dir!r}, "
                f"output={output_dir!r}; publish_error={publish_error!r}"
            ) from rollback_error
        raise
    finally:
        if not rollback_failed and staging_dir is not None and os.path.exists(staging_dir):
            shutil.rmtree(staging_dir)


def main(argv=None):
    pipeline_started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args(argv)
    tokenizer_dir = args.output_dir or os.path.join(get_base_dir(), tokenizer_slot(args.tokenizer_type))
    if os.path.isfile(os.path.join(tokenizer_dir, "tokenizer_meta.json")):
        require_tokenizer_type(tokenizer_dir, args.tokenizer_type)
    vocab_size_plan = {
        "mode": "explicit",
        "resolved_vocab_size": args.vocab_size,
    }
    validate_args(args)

    print_stage(1, 6, "validating configuration")
    print(f"max_chars: {args.max_chars:,}")
    print(f"doc_cap: {args.doc_cap:,}")
    print(f"native_buffer_size: {args.native_buffer_size:,}")
    print(f"vocab_size: {args.vocab_size:,}")
    print("vocab_size_plan: " + json.dumps(vocab_size_plan, ensure_ascii=False, sort_keys=True))
    print(f"corpus_manifest: {args.corpus_manifest}")
    print("data_order: sequential")
    print(f"tokenizer type: {args.tokenizer_type}")
    if args.tokenizer_type == "bpe":
        print(f"pretokenizer: {args.pretokenizer}")

    print_stage(2, 6, "validating corpus manifest and parquet inputs")
    manifest_started = time.perf_counter()
    corpus_manifest = load_corpus_manifest(
        args.corpus_manifest,
        data_dir=args.data_dir,
        max_chars=args.max_chars,
    )
    audit_records = (
        load_tokenizer_training_audits(
            args.data_audit_report,
            corpus_manifest,
        )
        if args.data_audit_report
        else []
    )
    resource_preflight = tokenizer_training_resource_preflight(
        memory_budget_gib=args.memory_preflight_gib,
    )
    safe_budget = native_training_memory_limit(resource_preflight)
    # The iterator retains a row group while RustBPE builds its vocabulary.
    corpus_limit = None if safe_budget is None else max(1, safe_budget // 4)
    rust_limit = None if safe_budget is None else safe_budget - corpus_limit
    if rust_limit == 0:
        raise ValueError("Memory budget is too small to fund both Parquet input and RustBPE")
    resource_preflight["corpus_input_limit_bytes"] = corpus_limit
    resource_preflight["rustbpe_limit_bytes"] = rust_limit
    preflight_status = (
        "REPORT_ONLY" if resource_preflight["safe_budget_bytes"] == 0 else "ESTIMATE_LIMITS_ENABLED"
    )
    print(
        "Memory limit: "
        f"safe_budget={format_gib(resource_preflight['safe_budget_bytes'])}, "
        f"budget_source={resource_preflight['budget_source']}, "
        f"available_ram={format_gib(resource_preflight['available_ram_bytes'])}, "
        f"free_swap={format_gib(resource_preflight['free_swap_bytes'])}, "
        f"status={preflight_status}",
        flush=True,
    )
    dry_run_summary = dry_run_corpus_manifest(
        corpus_manifest,
        doc_cap=args.doc_cap,
        require_char_budgets=args.dry_run,
        memory_limit_bytes=corpus_limit,
    )
    print(
        "Corpus manifest: "
        f"{dry_run_summary['datasets']:,} datasets, "
        f"{dry_run_summary['files']:,} parquet files, "
        f"{dry_run_summary['char_budget']:,} planned chars",
        flush=True,
    )
    for dataset in corpus_manifest["datasets"]:
        print(
            f"  - {dataset['name']} domain={dataset['domain']} "
            f"weight={dataset['weight']:g} budget={dataset['char_budget']:,} "
            f"files={len(dataset['paths']):,}",
            flush=True,
        )
    if audit_records:
        print(
            "Data audit coverage: "
            f"{len(audit_records):,} full report(s), all selected Parquet files "
            "authenticated as train",
            flush=True,
        )
    else:
        print(
            "Data audit coverage: "
            + (
                "BYPASSED FOR DRY-RUN ONLY"
                if args.dry_run
                else "BYPASSED BY --allow-unaudited-data (diagnostic artifact)"
            ),
            flush=True,
        )
    manifest_time = time.perf_counter() - manifest_started
    print(f"Manifest/input validation time: {manifest_time:.2f}s", flush=True)
    if args.dry_run:
        print("[tok_train] dry-run complete", flush=True)
        return
    all_train_paths = [path for dataset in corpus_manifest["datasets"] for path in dataset["paths"]]
    train_file_records = parquet_file_records(
        all_train_paths,
        data_dir=corpus_manifest["data_root"],
        split="train",
    )
    print_stage(3, 6, "building effective-text stream")
    stream_started = time.perf_counter()
    stats = {}
    corpus_text_iter = iter_manifest_training_texts(
        corpus_manifest,
        doc_cap=args.doc_cap,
        sampling_seed=args.sampling_seed,
        stats=stats,
        memory_limit_bytes=corpus_limit,
    )

    print_stage(4, 6, "building tokenizer vocabulary")
    t0 = time.perf_counter()
    if args.tokenizer_type == "word":
        from nanochat.tokenizer.word_tokenizer import WordTokenizer

        tokenizer = WordTokenizer.train_from_iterator(
            corpus_text_iter, args.vocab_size, memory_limit_bytes=rust_limit
        )
    else:
        tokenizer = RustBPETokenizer.train_from_iterator(
            corpus_text_iter,
            args.vocab_size,
            memory_limit_bytes=rust_limit,
            pretokenizer=args.pretokenizer,
            buffer_size=args.native_buffer_size,
        )
    train_time = time.perf_counter() - t0
    stream_setup_time = t0 - stream_started
    native_training_stats = tokenizer.get_last_training_stats()
    print_stage(5, 6, "validating vocabulary and byte lengths")
    validation_started = time.perf_counter()
    if args.tokenizer_type == "bpe":
        validate_trained_vocab_size(tokenizer, args.vocab_size)
    else:
        print(f"Word vocabulary: {tokenizer.get_vocab_size():,} / {args.vocab_size:,} slots")
    if stats.get("effective_chars", 0) < args.max_chars:
        raise RuntimeError(
            "Tokenizer corpus was exhausted before --max-chars: "
            f"observed {stats.get('effective_chars', 0):,} < requested {args.max_chars:,}."
        )
    print(f"Training time: {train_time:.2f}s")
    print(
        "Training text: "
        f"effective={stats.get('effective_docs', 0):,} docs/"
        f"{stats.get('effective_chars', 0):,} chars; "
        f"source={stats.get('source_docs', 0):,} docs/"
        f"{stats.get('source_chars', 0):,} chars"
    )
    token_bytes = build_token_bytes(tokenizer)
    vocabulary_validation_time = time.perf_counter() - validation_started

    metadata = {
        "doc_cap": args.doc_cap,
        "sampling_seed": args.sampling_seed,
        "sampling_method": "shuffled_row_groups_rows_and_random_document_windows_v2",
        "native_buffer_size": args.native_buffer_size,
        "max_chars": args.max_chars,
        "observed_effective_chars": stats.get("effective_chars", 0),
        "observed_effective_docs": stats.get("effective_docs", 0),
        "observed_source_chars": stats.get("source_chars", 0),
        "observed_source_docs": stats.get("source_docs", 0),
        "native_training_stats": native_training_stats,
        "vocab_size_plan": vocab_size_plan,
        "resource_preflight": resource_preflight,
        "data_audits": [
            {
                "path": record["path"],
                "sha256": record["identity"]["sha256"],
                "report_fingerprint": record["payload"]["report_fingerprint"],
                "data_fingerprint": record["payload"]["data_fingerprint"],
                "tokenizer_training_eligible": True,
            }
            for record in audit_records
        ],
        "unaudited_training_data": bool(args.allow_unaudited_data),
        "corpus_manifest": {
            "path": corpus_manifest["path"],
            "schema": CORPUS_MANIFEST_SCHEMA,
            "data_root": corpus_manifest["data_root"],
            "datasets": [
                {
                    "name": dataset["name"],
                    "domain": dataset["domain"],
                    "weight": dataset["weight"],
                    "path_pattern": dataset["path_pattern"],
                    "file_count": len(dataset["paths"]),
                    "char_budget": dataset["char_budget"],
                    "min_chars": dataset["min_chars"],
                    "min_docs": dataset["min_docs"],
                }
                for dataset in corpus_manifest["datasets"]
            ],
        },
        "corpus_dataset_stats": stats.get("datasets", []),
        "source_train_files": [
            {
                "relative_path": record["relative_path"],
                "split": record["split"],
                "size_bytes": record["size_bytes"],
                "mtime_ns": record["mtime_ns"],
            }
            for record in train_file_records
        ],
        "data_order": "shuffled_row_groups_and_rows_within_dataset",
        "data_layout": "corpus_manifest",
        "shard_order": "manifest_glob_sorted_before_row_group_shuffle",
        "source_data_layout": "corpus_manifest_relative_globs_sizes_and_mtimes",
        "split_pattern_name": tokenizer.pretokenizer,
        "train_time_seconds": train_time,
    }
    print_stage(6, 6, "revalidating data evidence and writing tokenizer artifacts")
    publish_started = time.perf_counter()
    require_unchanged_file_snapshot(
        corpus_manifest["path"],
        corpus_manifest["identity"],
    )
    require_tokenizer_training_audits_unchanged(audit_records)
    write_tokenizer_artifacts(
        tokenizer,
        token_bytes,
        tokenizer_dir,
        metadata,
    )
    publish_time = time.perf_counter() - publish_started
    total_time = time.perf_counter() - pipeline_started
    print(
        "Tokenizer timing: "
        f"manifest={manifest_time:.2f}s, "
        f"stream_setup={stream_setup_time:.2f}s, "
        f"vocab_train={train_time:.2f}s, "
        f"vocab_validation={vocabulary_validation_time:.2f}s, "
        f"publish={publish_time:.2f}s, "
        f"total={total_time:.2f}s",
        flush=True,
    )
    print("[tok_train] complete", flush=True)


if __name__ == "__main__":
    main()
