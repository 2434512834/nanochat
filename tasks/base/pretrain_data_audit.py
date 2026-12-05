"""
Audit pretraining parquet shards before tokenizer/base training.

This is a read-only audit. Sample mode bounds the memory-heavy similarity
indexes with a deterministic sample. Full mode means every integrity and
similarity document is retained, and fails closed if the configured RAM budget
cannot support that evidence scope.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.data_quality.data_integrity import validate_pretrain_text_parquet_manifest
from nanochat.data_quality.unicode_controls import (
    UNICODE_POLICY_VERSION,
    invalid_control_codepoints,
    iter_format_controls,
)
from nanochat.data_quality.data_poisoning import detect_semantic_poisoning
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.data_quality.data_value import document_value_signals
from nanochat.data_loaders.dataset import (
    MAX_SHARD,
    list_parquet_files,
    load_parquet_split_paths,
)
from tasks.eval_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
    parse_jsonl_bytes,
    require_unchanged_file_snapshot,
    stable_file_snapshot,
    validate_output_target,
)
from nanochat.model.fim import FIM_TOKENS
from nanochat.fingerprints import (
    benchmark_file_set_fingerprint_from_entries,
    canonical_report_fingerprint,
    content_file_entries,
    content_file_set_fingerprint_from_entries,
    strict_json_loads,
    validate_report_fingerprint,
)
from nanochat.runtime.paths import get_base_dir
from nanochat.data_quality.text_cleaning import normalize_nfc_casefold_key as normalize_text
from nanochat.data_quality.text_cleaning import semantic_text_key
from nanochat.tokenizer.tokenizer import TOKENIZER_ADDED_TOKENS, load_tokenizer_from_dir, count_han_chars

AUDIT_SCHEMA = "nanochat.pretrain_data_audit.v3"
SIMHASH_BITS = 64
DEFAULT_SIMHASH_BANDS = 16
NEAR_DUPLICATE_JACCARD = 0.80
FORMAL_MIN_NEAR_DUPLICATE_HAMMING = 12

CODE_RE = re.compile(
    r"(^|\n)\s*(def |class |function |import |from .* import |#include|public static|fn main)|[{};]{2,}"
)
MATH_RE = re.compile(r"(?:\d\s*[+\-*/=^]\s*\d)|(?:\\(?:frac|sum|int|sqrt))|[∑√≈≤≥]")
LOW_QUALITY_TEMPLATE_RE = re.compile(
    r"(?:click here|subscribe|all rights reserved|免责声明|点击这里|关注公众号|版权所有)", re.I
)
RESERVED_TOKEN_RE = re.compile("|".join(re.escape(token) for token in TOKENIZER_ADDED_TOKENS))
NON_FIM_RESERVED_TOKEN_RE = re.compile(
    "|".join(re.escape(token) for token in TOKENIZER_ADDED_TOKENS if token not in FIM_TOKENS)
)
MAX_WITHIN_SPLIT_DUPLICATE_RATIO = 0.01
MAX_LOW_QUALITY_TEMPLATE_RATIO = 0.05
DEFAULT_MAX_AUDIT_MEMORY_BYTES = 4 * 1024**3
DEFAULT_AUDIT_ROW_BATCH_SIZE = 1024
DEFAULT_MAX_SIMILARITY_DOCS_PER_SPLIT = 10_000
MAX_REPORTED_EXAMPLES = 100


def resolve_similarity_docs_limit(audit_mode, requested_limit):
    """Resolve the similarity scope without letting ``full`` mean sampled."""
    if audit_mode not in {"sample", "full"}:
        raise ValueError("audit_mode must be 'sample' or 'full'")
    if requested_limit is not None and (
        isinstance(requested_limit, bool)
        or not isinstance(requested_limit, int)
        or requested_limit < 0
    ):
        raise ValueError("max similarity documents must be a non-negative integer")
    if audit_mode == "full":
        if requested_limit not in {None, 0}:
            raise ValueError(
                "--audit-mode full conflicts with a non-zero --max-similarity-docs-per-split"
            )
        return 0
    return DEFAULT_MAX_SIMILARITY_DOCS_PER_SPLIT if requested_limit is None else requested_limit


def is_production_authenticated_custom_corpus(identity):
    """Require both content authentication and reserved-token attestation."""
    return bool(
        isinstance(identity, dict)
        and identity.get("reserved_token_strings_contract") == "manifest_attested"
    )


MAX_REPORTED_ERRORS = 1000


def digest_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_parquet_files(paths, *, root=None, splits):
    """Address every shard by relative path, declared split, and content."""
    entries = content_file_entries(paths, root=root, splits=splits)
    return content_file_set_fingerprint_from_entries(entries), entries


def snapshot_benchmark_files(paths):
    """Read each benchmark once and bind parsing to those authenticated bytes."""
    benchmark_paths = [Path(path).resolve() for path in paths or []]
    if not benchmark_paths:
        return None, [], []
    if len(set(benchmark_paths)) != len(benchmark_paths):
        raise ValueError("benchmark files must not be repeated")
    common_root = Path(os.path.commonpath([str(path.parent) for path in benchmark_paths]))
    entries = []
    snapshots = []
    for path in benchmark_paths:
        try:
            relative_path = path.relative_to(common_root).as_posix()
        except ValueError:
            relative_path = path.name
        data, identity = stable_file_snapshot(path)
        sha256 = identity["sha256"]
        if not isinstance(sha256, str) or not sha256.startswith("sha256:"):
            raise RuntimeError(f"{path}: stable benchmark snapshot has no SHA-256")
        entry = {
            "relative_path": relative_path,
            "bytes": identity["bytes"],
            "sha256": sha256.removeprefix("sha256:"),
        }
        entries.append(entry)
        snapshots.append(
            {
                "path": path,
                "relative_path": relative_path,
                "data": data,
                "identity": identity,
            }
        )
    entries.sort(key=lambda item: item["relative_path"])
    if len({entry["relative_path"] for entry in entries}) != len(entries):
        raise ValueError("benchmark files must have unique relative paths")
    return (
        benchmark_file_set_fingerprint_from_entries(entries),
        entries,
        snapshots,
    )


def _normalized_text_shingles(normalized, *, width=5, max_shingles=2048):
    if len(normalized) < max(16, width):
        return ()
    count = len(normalized) - width + 1
    if count <= max_shingles:
        return tuple(normalized[index : index + width] for index in range(count))
    # Cover the whole document deterministically without retaining unbounded text.
    indices = sorted(
        {round(index * (count - 1) / (max_shingles - 1)) for index in range(max_shingles)}
    )
    return tuple(normalized[index : index + width] for index in indices)


def shingle_hash_values(shingles):
    return tuple(
        int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "little")
        for shingle in shingles
    )


def simhash_values(values):
    if not values:
        return None
    weights = [0] * SIMHASH_BITS
    for value in values:
        for bit in range(SIMHASH_BITS):
            weights[bit] += 1 if value & (1 << bit) else -1
    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return result


def hamming_distance(left, right):
    return (left ^ right).bit_count()


def shingle_jaccard_sets(left_set, right_set):
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


class SimhashIndex:
    """Small LSH index; Jaccard confirmation is applied by audit callers."""

    def __init__(self, bands=DEFAULT_SIMHASH_BANDS):
        if isinstance(bands, bool) or not isinstance(bands, int) or bands < 1:
            raise ValueError("bands must be a positive integer")
        if SIMHASH_BITS % bands:
            raise ValueError(f"bands must divide {SIMHASH_BITS}")
        self.bands = bands
        self.band_bits = SIMHASH_BITS // bands
        self.mask = (1 << self.band_bits) - 1
        self.buckets = defaultdict(list)

    def add(self, value, payload):
        if value is None:
            return
        for band in range(self.bands):
            key = (band, (value >> (band * self.band_bits)) & self.mask)
            self.buckets[key].append((value, payload))

    def nearest(self, value, max_distance=12, accept=None):
        if value is None:
            return None
        if (
            isinstance(max_distance, bool)
            or not isinstance(max_distance, int)
            or not 0 <= max_distance <= SIMHASH_BITS
        ):
            raise ValueError(f"max_distance must be an integer in [0, {SIMHASH_BITS}]")
        candidates = {}
        for band in range(self.bands):
            key = (band, (value >> (band * self.band_bits)) & self.mask)
            for candidate, payload in self.buckets.get(key, ()):
                candidates.setdefault((candidate, id(payload)), (candidate, payload))
        best = None
        for candidate, payload in candidates.values():
            distance = hamming_distance(value, candidate)
            if (
                distance <= max_distance
                and (accept is None or accept(payload))
                and (best is None or distance < best[0])
            ):
                best = (distance, payload)
        return best


class ExactHashIndex:
    """Disk-backed exact/normalized hash index with bounded Python memory.

    Full-corpus exact duplicate and train/validation leakage evidence must not
    inherit the in-memory SimHash sample cap.  SQLite keeps those fixed-size
    hashes on disk; only report examples remain in Python memory.
    """

    def __init__(self, parent_dir=None):
        if parent_dir is None:
            parent = Path(get_base_dir()) / "tmp" / "pretrain_data_audit"
            parent.mkdir(parents=True, exist_ok=True)
            parent_dir = str(parent)
        else:
            parent = Path(parent_dir).resolve()
            if not parent.is_dir():
                raise FileNotFoundError(f"exact audit index directory not found: {parent}")
            parent_dir = str(parent)
        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix="nanochat-pretrain-exact-index-",
            dir=parent_dir,
        )
        self.work_dir = Path(self._temporary_directory.name)
        database_path = self.work_dir / "hashes.sqlite3"
        self.connection = sqlite3.connect(database_path)
        self.connection.execute("PRAGMA journal_mode=OFF")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute("PRAGMA cache_size=-65536")
        self.connection.execute("PRAGMA locking_mode=EXCLUSIVE")
        self.connection.execute(
            """
            CREATE TABLE exact_docs (
                split INTEGER NOT NULL,
                digest BLOB NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (split, digest)
            ) WITHOUT ROWID
            """
        )
        self.connection.execute(
            """
            CREATE TABLE normalized_docs (
                split INTEGER NOT NULL,
                digest BLOB NOT NULL,
                doc_digest BLOB NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (split, digest)
            ) WITHOUT ROWID
            """
        )
        self.closed = False

    def _lookup_exact(self, split_id, digest):
        return self.connection.execute(
            "SELECT source FROM exact_docs WHERE split=? AND digest=?",
            (split_id, digest),
        ).fetchone()

    def _lookup_normalized(self, split_id, digest):
        return self.connection.execute(
            "SELECT doc_digest, source FROM normalized_docs WHERE split=? AND digest=?",
            (split_id, digest),
        ).fetchone()

    def record(self, split, *, source, doc_hash, normalized_hash):
        """Record one document and return duplicate/leak first-source matches."""
        if self.closed:
            raise RuntimeError("exact audit hash index is closed")
        if split not in {"train", "val"}:
            raise ValueError("exact audit split must be 'train' or 'val'")
        split_id = 0 if split == "train" else 1
        doc_digest = bytes.fromhex(doc_hash)
        normalized_digest = bytes.fromhex(normalized_hash)

        exact_row = self._lookup_exact(split_id, doc_digest)
        if exact_row is None:
            self.connection.execute(
                "INSERT INTO exact_docs(split, digest, source) VALUES (?, ?, ?)",
                (split_id, doc_digest, source),
            )
        normalized_row = self._lookup_normalized(split_id, normalized_digest)
        if normalized_row is None:
            self.connection.execute(
                "INSERT INTO normalized_docs(split, digest, doc_digest, source) "
                "VALUES (?, ?, ?, ?)",
                (split_id, normalized_digest, doc_digest, source),
            )

        train_exact_row = train_normalized_row = None
        if split == "val":
            train_exact_row = self._lookup_exact(0, doc_digest)
            train_normalized_row = self._lookup_normalized(0, normalized_digest)

        return {
            "exact_duplicate_source": exact_row[0] if exact_row is not None else None,
            "normalized_duplicate_source": (
                normalized_row[1]
                if normalized_row is not None
                and exact_row is None
                and normalized_row[0] != doc_digest
                else None
            ),
            "train_exact_source": (train_exact_row[0] if train_exact_row is not None else None),
            "train_normalized_source": (
                train_normalized_row[1]
                if train_normalized_row is not None
                and train_exact_row is None
                and train_normalized_row[0] != doc_digest
                else None
            ),
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.connection.commit()
        finally:
            self.connection.close()
            self._temporary_directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        self.close()


def content_bucket(text):
    if CODE_RE.search(text):
        return "code"
    if MATH_RE.search(text):
        return "math"
    han = count_han_chars(text)
    latin = sum(ch.isascii() and ch.isalpha() for ch in text)
    if han > 0 and han >= latin:
        return "zh"
    if latin > 0:
        return "en"
    return "other"


def is_low_quality_template(text):
    if LOW_QUALITY_TEMPLATE_RE.search(text):
        return True
    lines = []
    for line in text.splitlines():
        normalized = normalize_text(line)
        if normalized:
            lines.append(normalized)
    return len(lines) >= 4 and len(set(lines)) <= max(1, len(lines) // 3)


BENCHMARK_TEXT_KEYS = ("text", "prompt", "question", "instruction", "code")


def _benchmark_records(snapshot):
    path = snapshot["path"]
    data = snapshot["data"]
    suffix = path.suffix.casefold()
    if suffix == ".jsonl":
        return [
            (f"{path}:{line_number}", payload)
            for line_number, payload in parse_jsonl_bytes(data, source=path)
        ]
    if suffix == ".json":
        payload = strict_json_loads(data, source=path)
        if isinstance(payload, list):
            if not payload:
                raise ValueError(f"{path}: benchmark JSON array cannot be empty")
            return [(f"{path}:item{index}", item) for index, item in enumerate(payload, start=1)]
        return [(str(path), payload)]
    if suffix not in {".txt", ".text"}:
        raise ValueError(
            f"{path}: unsupported benchmark format; expected .json, .jsonl, .txt, or .text"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: benchmark text must be UTF-8: {exc}") from exc
    return [
        (f"{path}:{line_number}", line.strip())
        for line_number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]


def _benchmark_candidates(payload, *, source):
    if isinstance(payload, str):
        candidates = [payload]
    elif isinstance(payload, dict):
        present_keys = [key for key in BENCHMARK_TEXT_KEYS if key in payload]
        if not present_keys:
            raise ValueError(
                f"{source}: benchmark object has none of the supported text fields "
                f"{BENCHMARK_TEXT_KEYS}"
            )
        invalid_keys = [key for key in present_keys if not isinstance(payload[key], str)]
        if invalid_keys:
            raise ValueError(
                f"{source}: benchmark text field(s) must be strings: " + ", ".join(invalid_keys)
            )
        candidates = [payload[key] for key in present_keys]
    else:
        raise ValueError(
            f"{source}: benchmark record must be a string or object, got {type(payload).__name__}"
        )
    normalized_candidates = []
    for candidate in candidates:
        normalized = semantic_text_key(candidate)
        if not normalized:
            raise ValueError(f"{source}: benchmark text cannot be empty after normalization")
        normalized_candidates.append(normalized)
    return normalized_candidates


def load_benchmark_references(snapshots):
    snapshots = list(snapshots or [])
    if snapshots and not (
        isinstance(snapshots[0], dict) and {"path", "data", "identity"} <= set(snapshots[0])
    ):
        _fingerprint, _entries, snapshots = snapshot_benchmark_files(snapshots)
    hashes = {}
    simhash_index = SimhashIndex()
    reference_count = 0
    seen_normalized = set()
    for snapshot in snapshots or []:
        records = _benchmark_records(snapshot)
        if not records:
            raise ValueError(f"{snapshot['path']}: benchmark file has no records")
        for source, payload in records:
            for normalized in _benchmark_candidates(payload, source=source):
                if normalized in seen_normalized:
                    continue
                seen_normalized.add(normalized)
                hash_values_for_candidate = shingle_hash_values(
                    _normalized_text_shingles(normalized)
                )
                hashes_for_candidate = frozenset(hash_values_for_candidate)
                hashes[digest_text(normalized)] = source
                simhash_index.add(
                    simhash_values(hash_values_for_candidate),
                    {"source": source, "shingle_hashes": hashes_for_candidate},
                )
                reference_count += 1
    return hashes, simhash_index, reference_count


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * pct)
    return ordered[index]


def length_summary(lengths):
    if not lengths:
        return {"min": None, "p50": None, "p90": None, "p99": None, "max": None, "mean": None}
    return {
        "min": min(lengths),
        "p50": percentile(lengths, 0.50),
        "p90": percentile(lengths, 0.90),
        "p99": percentile(lengths, 0.99),
        "max": max(lengths),
        "mean": sum(lengths) / len(lengths),
    }


class StreamingLengthSummary:
    """Full-stream length statistics with bounded histogram memory."""

    EXACT_MAX = 100_000

    def __init__(self):
        self.counts = [0] * (self.EXACT_MAX + 1)
        self.overflow_counts = defaultdict(int)
        self.count = 0
        self.total = 0
        self.minimum = None
        self.maximum = None

    def add(self, length):
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("document length must be a non-negative integer")
        self.count += 1
        self.total += length
        self.minimum = length if self.minimum is None else min(self.minimum, length)
        self.maximum = length if self.maximum is None else max(self.maximum, length)
        if length <= self.EXACT_MAX:
            self.counts[length] += 1
        else:
            self.overflow_counts[length.bit_length() - 1] += 1

    def _percentile(self, pct):
        if self.count == 0:
            return None
        target = round((self.count - 1) * pct) + 1
        cumulative = 0
        for length, count in enumerate(self.counts):
            cumulative += count
            if cumulative >= target:
                return length
        for exponent in sorted(self.overflow_counts):
            cumulative += self.overflow_counts[exponent]
            if cumulative >= target:
                # Deterministic lower-bound representative for the logarithmic
                # overflow bin. Min/max and mean remain exact.
                return 1 << exponent
        raise RuntimeError("length histogram count mismatch")

    def summary(self):
        if self.count == 0:
            return length_summary([])
        return {
            "min": self.minimum,
            "p50": self._percentile(0.50),
            "p90": self._percentile(0.90),
            "p99": self._percentile(0.99),
            "max": self.maximum,
            "mean": self.total / self.count,
        }


def select_sample_paths(paths, max_shards):
    if max_shards <= 0 or len(paths) <= max_shards:
        return list(paths)
    if max_shards == 1:
        return [paths[len(paths) // 2]]
    last_index = len(paths) - 1
    indices = sorted({round(i * last_index / (max_shards - 1)) for i in range(max_shards)})
    return [paths[index] for index in indices]


def select_sample_indices(length, limit):
    """Select evenly-spaced indices while retaining deterministic endpoints."""
    if length < 0:
        raise ValueError("length must be non-negative")
    if limit <= 0 or length <= limit:
        return list(range(length))
    if limit == 1:
        return [length // 2]
    return sorted({round(index * (length - 1) / (limit - 1)) for index in range(limit)})


def distribute_limit(total, buckets):
    """Distribute a positive global cap uniformly across sampled buckets."""
    if buckets < 1:
        return []
    if total <= 0:
        return [None] * buckets
    quotient, remainder = divmod(total, buckets)
    result = [quotient] * buckets
    for index in select_sample_indices(buckets, remainder) if remainder else ():
        result[index] += 1
    return result


def selected_index_plan(length, limit):
    """Return bounded indices without materializing ``range(length)`` for full scans."""
    if length < 0:
        raise ValueError("length must be non-negative")
    if limit is None or limit <= 0 or length <= limit:
        return range(length)
    return select_sample_indices(length, limit)


def iter_selected_text_rows(parquet_file, row_group_idx, indices, *, batch_size):
    """Yield selected ``(row_index, text)`` pairs through bounded Arrow batches."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("audit row batch size must be a positive integer")
    if not indices:
        return
    target_position = 0
    row_offset = 0
    target_count = len(indices)
    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        row_groups=[row_group_idx],
        columns=["text"],
        use_threads=False,
    ):
        column = batch.column(0)
        batch_end = row_offset + len(column)
        while target_position < target_count and indices[target_position] < batch_end:
            row_index = indices[target_position]
            yield row_index, column[row_index - row_offset].as_py()
            target_position += 1
        row_offset = batch_end
        if target_position >= target_count:
            break
    if target_position != target_count:
        raise RuntimeError(
            f"row group {row_group_idx} ended before selected row {indices[target_position]}"
        )


def source_id(path, row_group_idx, row_idx):
    return f"{os.path.basename(path)}:rg{row_group_idx}:row{row_idx}"


def strip_private_rows(split_report):
    return {key: value for key, value in split_report.items() if not key.startswith("_")}


def audit_split(
    name,
    paths,
    *,
    max_shards=16,
    max_row_groups_per_shard=4,
    max_docs=10000,
    max_chars_per_doc=20000,
    prefix_chars=512,
    tokenizer=None,
    benchmark_hashes=None,
    benchmark_simhash_index=None,
    near_duplicate_hamming=12,
    max_audit_memory_bytes=DEFAULT_MAX_AUDIT_MEMORY_BYTES,
    max_similarity_docs=DEFAULT_MAX_SIMILARITY_DOCS_PER_SPLIT,
    row_batch_size=DEFAULT_AUDIT_ROW_BATCH_SIZE,
    exact_index=None,
    exact_index_dir=None,
    reserved_token_re=RESERVED_TOKEN_RE,
):
    if name not in {"train", "val"}:
        raise ValueError("audit split name must be 'train' or 'val'")
    for parameter_name, value in (
        ("max_shards", max_shards),
        ("max_row_groups_per_shard", max_row_groups_per_shard),
        ("max_docs", max_docs),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{parameter_name} must be an integer")
    if (
        isinstance(max_chars_per_doc, bool)
        or not isinstance(max_chars_per_doc, int)
        or max_chars_per_doc < 1
    ):
        raise ValueError("max_chars_per_doc must be a positive integer")
    if isinstance(prefix_chars, bool) or not isinstance(prefix_chars, int) or prefix_chars < 1:
        raise ValueError("prefix_chars must be a positive integer")
    if (
        isinstance(near_duplicate_hamming, bool)
        or not isinstance(near_duplicate_hamming, int)
        or not 0 <= near_duplicate_hamming < DEFAULT_SIMHASH_BANDS
    ):
        raise ValueError(
            f"near_duplicate_hamming must be an integer in [0, {DEFAULT_SIMHASH_BANDS - 1}]"
        )
    if (
        isinstance(max_audit_memory_bytes, bool)
        or not isinstance(max_audit_memory_bytes, int)
        or max_audit_memory_bytes < 1
    ):
        raise ValueError("max_audit_memory_bytes must be a positive integer")
    if (
        isinstance(max_similarity_docs, bool)
        or not isinstance(max_similarity_docs, int)
        or max_similarity_docs < 0
    ):
        raise ValueError("max_similarity_docs must be a non-negative integer")
    if (
        isinstance(row_batch_size, bool)
        or not isinstance(row_batch_size, int)
        or row_batch_size < 1
    ):
        raise ValueError("row_batch_size must be a positive integer")
    if exact_index is not None and exact_index_dir is not None:
        raise ValueError("exact_index and exact_index_dir are mutually exclusive")
    owns_exact_index = exact_index is None
    if owns_exact_index:
        exact_index = ExactHashIndex(exact_index_dir)
    selected_paths = select_sample_paths(paths, max_shards)
    # A global document cap smaller than the selected shard count used to make
    # the report claim many sampled shards while only reading the first one.
    # Reduce and re-space the shard set so every reported shard gets a quota.
    if max_docs > 0 and len(selected_paths) > max_docs:
        selected_paths = [
            selected_paths[index] for index in select_sample_indices(len(selected_paths), max_docs)
        ]
    per_shard_limits = distribute_limit(max_docs, len(selected_paths))
    files = []
    errors = []
    invalid_record_count = 0
    duplicate_docs = []
    duplicate_doc_count = 0
    duplicate_prefixes = []
    duplicate_prefix_count = 0
    overlong = []
    lengths = StreamingLengthSummary()
    empty_docs = 0
    cjk_docs = 0
    ascii_heavy_docs = 0
    seen_prefixes = {}
    normalized_duplicates = []
    normalized_duplicate_count = 0
    near_duplicates = []
    near_duplicate_count = 0
    near_index = SimhashIndex()
    content_counts = dict.fromkeys(("zh", "en", "code", "math", "other"), 0)
    low_quality_templates = []
    low_quality_template_count = 0
    reserved_token_strings = []
    reserved_token_string_count = 0
    unicode_counts = defaultdict(int)
    unicode_examples = []
    unicode_documents = unicode_blocked_documents = 0
    content_safety_examples = []
    poisoning_prefixes = []
    poisoning_rng = random.Random(0)
    poisoning_prefix_limit = 2048
    poisoning_max_chars = 4096
    content_safety_doc_count = 0
    high_risk_content_safety_doc_count = 0
    other_blocked_content_safety_doc_count = 0
    content_safety_by_category = defaultdict(int)
    content_safety_by_severity = defaultdict(int)
    data_value_flag_counts = defaultdict(int)
    data_value_examples = []
    structured_doc_count = 0
    code_like_doc_count = 0
    minified_code_like_doc_count = 0
    language_mix_sums = defaultdict(float)
    information_density_sum = 0.0
    char_entropy_sum = 0.0
    repeated_line_ratio_sum = 0.0
    overlong_doc_count = 0
    token_count = 0
    tokens_by_content = Counter()
    tokenized_chars = 0
    tokenized_bytes = 0
    benchmark_contamination = []
    benchmark_near_contamination = []
    benchmark_contamination_count = 0
    benchmark_near_contamination_count = 0
    exact_doc_leaks = []
    exact_doc_leak_count = 0
    normalized_doc_leaks = []
    normalized_doc_leak_count = 0
    benchmark_hashes = benchmark_hashes or {}
    rows = []
    sampled_docs = 0
    estimated_memory_bytes = 0

    def add_error(payload):
        nonlocal invalid_record_count
        invalid_record_count += 1
        if len(errors) < MAX_REPORTED_ERRORS:
            errors.append(payload)

    # Build the similarity sample against the actual integrity-scan capacity of
    # every selected row group. A fixed quota per row group loses quota whenever
    # a short final row group cannot satisfy its share (for example 9,766/10,000
    # rows on CCI3-HQ). Selecting global ordinal positions fills from other row
    # groups while preserving deterministic, evenly spaced evidence.
    similarity_plans = []
    for path_index, path in enumerate(selected_paths):
        try:
            planning_parquet = pq.ParquetFile(path)
        except (OSError, pa.ArrowException):
            # The authoritative scan below records the diagnostic once.
            continue
        if "text" not in set(planning_parquet.schema_arrow.names):
            continue
        shard_limit = per_shard_limits[path_index]
        planned_row_group_limit = max_row_groups_per_shard
        if shard_limit is not None:
            planned_row_group_limit = (
                shard_limit
                if planned_row_group_limit <= 0
                else min(planned_row_group_limit, shard_limit)
            )
        planned_row_groups = select_sample_indices(
            planning_parquet.num_row_groups,
            planned_row_group_limit,
        )
        planned_group_limits = distribute_limit(
            0 if shard_limit is None else shard_limit,
            len(planned_row_groups),
        )
        for sampled_row_group_index, row_group_idx in enumerate(planned_row_groups):
            integrity_limit = planned_group_limits[sampled_row_group_index]
            if integrity_limit == 0:
                continue
            row_count = planning_parquet.metadata.row_group(row_group_idx).num_rows
            integrity_indices = selected_index_plan(row_count, integrity_limit)
            similarity_plans.append(
                {
                    "key": (path_index, row_group_idx),
                    "integrity_indices": integrity_indices,
                }
            )

    similarity_indices_by_group = {}
    planned_similarity_candidates = sum(len(plan["integrity_indices"]) for plan in similarity_plans)
    if max_similarity_docs <= 0:
        for plan in similarity_plans:
            similarity_indices_by_group[plan["key"]] = None
    else:
        similarity_target = min(
            planned_similarity_candidates,
            max_similarity_docs,
        )
        selected_global_positions = select_sample_indices(
            planned_similarity_candidates,
            similarity_target,
        )
        selected_position = 0
        global_offset = 0
        for plan in similarity_plans:
            integrity_indices = plan["integrity_indices"]
            group_end = global_offset + len(integrity_indices)
            selected_indices = []
            while (
                selected_position < len(selected_global_positions)
                and selected_global_positions[selected_position] < group_end
            ):
                local_position = selected_global_positions[selected_position] - global_offset
                selected_indices.append(integrity_indices[local_position])
                selected_position += 1
            similarity_indices_by_group[plan["key"]] = frozenset(selected_indices)
            global_offset = group_end

    for path_index, path in enumerate(selected_paths):
        try:
            pf = pq.ParquetFile(path)
        except Exception as exc:
            add_error(
                {
                    "path": str(path),
                    "row_group": None,
                    "row": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        files.append(
            {
                "path": str(path),
                "size_bytes": os.path.getsize(path),
                "num_rows": pf.metadata.num_rows,
                "num_row_groups": pf.num_row_groups,
            }
        )
        schema_names = set(pf.schema_arrow.names)
        if "text" not in schema_names:
            add_error(
                {
                    "path": str(path),
                    "row_group": None,
                    "row": None,
                    "error": f"missing text column; columns={sorted(schema_names)}",
                }
            )
            continue
        shard_limit = per_shard_limits[path_index]
        row_group_limit = max_row_groups_per_shard
        if shard_limit is not None:
            row_group_limit = (
                shard_limit if row_group_limit <= 0 else min(row_group_limit, shard_limit)
            )
        row_groups = select_sample_indices(pf.num_row_groups, row_group_limit)
        files[-1]["sampled_row_groups"] = row_groups
        per_row_group_limits = distribute_limit(
            0 if shard_limit is None else shard_limit,
            len(row_groups),
        )
        for sampled_row_group_index, row_group_idx in enumerate(row_groups):
            row_group_limit = per_row_group_limits[sampled_row_group_index]
            if row_group_limit == 0:
                continue
            row_count = pf.metadata.row_group(row_group_idx).num_rows
            sampled_row_indices = selected_index_plan(
                row_count,
                row_group_limit,
            )
            similarity_indices = similarity_indices_by_group.get(
                (path_index, row_group_idx),
                frozenset(),
            )
            try:
                row_iterator = iter_selected_text_rows(
                    pf,
                    row_group_idx,
                    sampled_row_indices,
                    batch_size=row_batch_size,
                )
                for row_idx, text in row_iterator:
                    src = source_id(path, row_group_idx, row_idx)
                    if not isinstance(text, str):
                        add_error(
                            {
                                "path": str(path),
                                "row_group": row_group_idx,
                                "row": row_idx,
                                "source": src,
                                "error": f"text must be str, got {type(text).__name__}",
                            }
                        )
                        continue
                    sampled_docs += 1
                    if len(poisoning_prefixes) < poisoning_prefix_limit:
                        poisoning_prefixes.append({"text": text[:poisoning_max_chars]})
                    else:
                        replace_index = poisoning_rng.randrange(sampled_docs)
                        if replace_index < poisoning_prefix_limit:
                            poisoning_prefixes[replace_index] = {"text": text[:poisoning_max_chars]}
                    char_count = len(text)
                    lengths.add(char_count)
                    if not text.strip():
                        empty_docs += 1
                    has_format_control = blocked_format_control = False
                    for item in iter_format_controls(text):
                        has_format_control = True
                        blocked_format_control |= not item.allowed
                        unicode_counts[item.codepoint] += 1
                        if unicode_counts[item.codepoint] == 1 and len(unicode_examples) < MAX_REPORTED_EXAMPLES:
                            unicode_examples.append({
                                "path": str(path), "row_group": row_group_idx, "row": row_idx,
                                "offset": item.offset, "codepoint": item.codepoint,
                                "name": item.name, "category": item.category,
                                "severity": item.severity, "allowed": item.allowed,
                                "reason": item.reason,
                            })
                    unicode_documents += has_format_control
                    unicode_blocked_documents += blocked_format_control
                    invalid_controls = sorted(
                        f"U+{ord(ch):04X}" for ch in invalid_control_codepoints(text, allow_cr=True)
                    )
                    if invalid_controls:
                        add_error(
                            {
                                "path": str(path),
                                "row_group": row_group_idx,
                                "row": row_idx,
                                "source": src,
                                "error": f"text contains invalid control characters: {invalid_controls}",
                            }
                        )
                    if "\ufffd" in text:
                        add_error(
                            {
                                "path": str(path),
                                "row_group": row_group_idx,
                                "row": row_idx,
                                "source": src,
                                "error": "text contains Unicode replacement character U+FFFD",
                            }
                        )
                    cjk_chars = count_han_chars(text)
                    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
                    if cjk_chars:
                        cjk_docs += 1
                    if char_count and ascii_chars / char_count >= 0.9:
                        ascii_heavy_docs += 1
                    bucket = content_bucket(text)
                    content_counts[bucket] += 1
                    value_signals = document_value_signals(text)
                    information_density_sum += value_signals.information_density
                    char_entropy_sum += value_signals.char_entropy
                    repeated_line_ratio_sum += value_signals.repeated_line_ratio
                    if value_signals.structure_score > 0:
                        structured_doc_count += 1
                    if value_signals.code_like:
                        code_like_doc_count += 1
                    if value_signals.minified_code_like:
                        minified_code_like_doc_count += 1
                    for language, ratio in value_signals.language_mix.items():
                        language_mix_sums[language] += ratio
                    for flag in value_signals.low_value_flags:
                        data_value_flag_counts[flag] += 1
                    if (
                        value_signals.low_value_flags
                        and len(data_value_examples) < MAX_REPORTED_EXAMPLES
                    ):
                        data_value_examples.append(
                            {
                                "source": src,
                                "char_count": char_count,
                                **value_signals.as_dict(),
                            }
                        )
                    if char_count > max_chars_per_doc:
                        overlong_doc_count += 1
                        if len(overlong) < MAX_REPORTED_EXAMPLES:
                            overlong.append(
                                {
                                    "source": src,
                                    "char_count": char_count,
                                    "max_chars": max_chars_per_doc,
                                }
                            )
                    if is_low_quality_template(text):
                        low_quality_template_count += 1
                        if len(low_quality_templates) < MAX_REPORTED_EXAMPLES:
                            low_quality_templates.append({"source": src, "char_count": char_count})
                    reserved_matches = sorted(set(reserved_token_re.findall(text)))
                    if reserved_matches:
                        reserved_token_string_count += 1
                        if len(reserved_token_strings) < MAX_REPORTED_EXAMPLES:
                            reserved_token_strings.append(
                                {
                                    "source": src,
                                    "tokens": reserved_matches,
                                }
                            )
                    safety_findings = scan_text_safety(text)
                    if safety_findings:
                        content_safety_doc_count += 1
                        high_risk = any(
                            finding.severity in BLOCKING_SEVERITIES for finding in safety_findings
                        )
                        if high_risk:
                            high_risk_content_safety_doc_count += 1
                        elif any(finding.category in BLOCKING_CATEGORIES for finding in safety_findings):
                            other_blocked_content_safety_doc_count += 1
                        for finding in safety_findings:
                            content_safety_by_category[finding.category] += 1
                            content_safety_by_severity[finding.severity] += 1
                        if len(content_safety_examples) < MAX_REPORTED_EXAMPLES:
                            content_safety_examples.append(
                                {
                                    "source": src,
                                    "high_risk": high_risk,
                                    "findings": [
                                        finding.as_dict() for finding in safety_findings[:5]
                                    ],
                                }
                            )
                    if tokenizer is not None and text:
                        ids = tokenizer.encode(text)
                        token_count += len(ids)
                        tokens_by_content[bucket] += len(ids)
                        tokenized_chars += len(text)
                        tokenized_bytes += len(text.encode("utf-8"))

                    normalized_text = semantic_text_key(text)
                    normalized_hash = digest_text(normalized_text)
                    doc_hash = digest_text(text)
                    exact_matches = exact_index.record(
                        name,
                        source=src,
                        doc_hash=doc_hash,
                        normalized_hash=normalized_hash,
                    )
                    exact_duplicate = exact_matches["exact_duplicate_source"] is not None
                    if exact_duplicate:
                        duplicate_doc_count += 1
                        if len(duplicate_docs) < MAX_REPORTED_EXAMPLES:
                            duplicate_docs.append(
                                {
                                    "source": src,
                                    "first_source": exact_matches["exact_duplicate_source"],
                                    "doc_hash": doc_hash,
                                }
                            )
                    if exact_matches["normalized_duplicate_source"] is not None:
                        normalized_duplicate_count += 1
                        if len(normalized_duplicates) < MAX_REPORTED_EXAMPLES:
                            normalized_duplicates.append(
                                {
                                    "source": src,
                                    "first_source": exact_matches["normalized_duplicate_source"],
                                    "normalized_hash": normalized_hash,
                                }
                            )
                    if exact_matches["train_exact_source"] is not None:
                        exact_doc_leak_count += 1
                        if len(exact_doc_leaks) < MAX_REPORTED_EXAMPLES:
                            exact_doc_leaks.append(
                                {
                                    "train_source": exact_matches["train_exact_source"],
                                    "val_source": src,
                                    "doc_hash": doc_hash,
                                }
                            )
                    if exact_matches["train_normalized_source"] is not None:
                        normalized_doc_leak_count += 1
                        if len(normalized_doc_leaks) < MAX_REPORTED_EXAMPLES:
                            normalized_doc_leaks.append(
                                {
                                    "train_source": exact_matches["train_normalized_source"],
                                    "val_source": src,
                                    "normalized_hash": normalized_hash,
                                }
                            )
                    exact_benchmark_match = normalized_hash in benchmark_hashes
                    if exact_benchmark_match:
                        benchmark_contamination_count += 1
                        if len(benchmark_contamination) < MAX_REPORTED_EXAMPLES:
                            benchmark_contamination.append(
                                {
                                    "source": src,
                                    "benchmark_source": benchmark_hashes[normalized_hash],
                                    "normalized_hash": normalized_hash,
                                }
                            )
                    if similarity_indices is not None and row_idx not in similarity_indices:
                        continue

                    prefix_hash = digest_text(normalized_text[:prefix_chars])
                    shingles = _normalized_text_shingles(normalized_text)
                    shingle_values = shingle_hash_values(shingles)
                    shingle_set = frozenset(shingle_values)
                    similarity_hash = simhash_values(shingle_values)
                    # Python container overhead dominates the fixed-size digests.
                    # The expensive indexes are bounded independently from the
                    # full streaming integrity scan.
                    row_memory_bytes = (
                        2048
                        + len(src.encode("utf-8"))
                        + len(shingle_set) * 80
                        + DEFAULT_SIMHASH_BANDS * 96
                    )
                    if estimated_memory_bytes + row_memory_bytes > max_audit_memory_bytes:
                        raise MemoryError(
                            f"{name} audit memory budget would be exceeded before document "
                            f"{src}: estimated>{max_audit_memory_bytes} bytes. "
                            "Increase --max-audit-memory-gib or lower "
                            "--max-similarity-docs-per-split."
                        )
                    estimated_memory_bytes += row_memory_bytes
                    row = {
                        "source": src,
                        "doc_hash": doc_hash,
                        "prefix_hash": prefix_hash,
                        "normalized_hash": normalized_hash,
                        "simhash64": None if similarity_hash is None else f"{similarity_hash:016x}",
                        "char_count": char_count,
                        "shingle_hashes": shingle_set,
                    }
                    near_match = near_index.nearest(
                        similarity_hash,
                        max_distance=near_duplicate_hamming,
                        accept=lambda payload, current_doc_hash=doc_hash, current_normalized_hash=normalized_hash, current_shingles=shingle_set: (
                            payload["doc_hash"] != current_doc_hash
                            and payload["normalized_hash"] != current_normalized_hash
                            and shingle_jaccard_sets(
                                current_shingles,
                                payload["shingle_hashes"],
                            )
                            >= NEAR_DUPLICATE_JACCARD
                        ),
                    )
                    if near_match is not None:
                        near_duplicate_count += 1
                        distance, first = near_match
                        if len(near_duplicates) < MAX_REPORTED_EXAMPLES:
                            near_duplicates.append(
                                {
                                    "source": src,
                                    "first_source": first["source"],
                                    "hamming_distance": distance,
                                }
                            )
                    near_index.add(similarity_hash, row)
                    if not exact_benchmark_match and benchmark_simhash_index is not None:
                        benchmark_match = benchmark_simhash_index.nearest(
                            similarity_hash,
                            max_distance=near_duplicate_hamming,
                            accept=lambda payload, current_shingles=shingle_set: (
                                shingle_jaccard_sets(
                                    current_shingles,
                                    payload["shingle_hashes"],
                                )
                                >= NEAR_DUPLICATE_JACCARD
                            ),
                        )
                        if benchmark_match is not None:
                            benchmark_near_contamination_count += 1
                            if len(benchmark_near_contamination) < MAX_REPORTED_EXAMPLES:
                                distance, benchmark_payload = benchmark_match
                                benchmark_near_contamination.append(
                                    {
                                        "source": src,
                                        "benchmark_source": benchmark_payload["source"],
                                        "hamming_distance": distance,
                                    }
                                )
                    if prefix_hash in seen_prefixes:
                        if not exact_duplicate:
                            duplicate_prefix_count += 1
                            if len(duplicate_prefixes) < MAX_REPORTED_EXAMPLES:
                                duplicate_prefixes.append(
                                    {
                                        "source": src,
                                        "first_source": seen_prefixes[prefix_hash],
                                        "prefix_hash": prefix_hash,
                                    }
                                )
                    else:
                        seen_prefixes[prefix_hash] = src
                    rows.append(row)
            except MemoryError:
                if owns_exact_index:
                    exact_index.close()
                raise
            except Exception as exc:
                add_error(
                    {
                        "path": str(path),
                        "row_group": row_group_idx,
                        "row": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    if owns_exact_index:
        exact_index.close()
    similarity_target_docs = (
        sampled_docs if max_similarity_docs <= 0 else min(sampled_docs, max_similarity_docs)
    )
    similarity_sample_complete = len(rows) == similarity_target_docs
    return {
        "name": name,
        "total_shards": len(paths),
        "sampled_shards": len(files),
        "sampled_files": files,
        "sampled_docs": sampled_docs,
        "similarity_sampled_docs": len(rows),
        "similarity_target_docs": similarity_target_docs,
        "similarity_sample_complete": similarity_sample_complete,
        "similarity_full_scan": len(rows) == sampled_docs,
        "invalid_records": invalid_record_count,
        "errors": errors,
        "duplicate_docs": duplicate_docs,
        "duplicate_doc_count": duplicate_doc_count,
        "duplicate_prefixes": duplicate_prefixes,
        "duplicate_prefix_count": duplicate_prefix_count,
        "normalized_duplicates": normalized_duplicates,
        "normalized_duplicate_count": normalized_duplicate_count,
        "near_duplicates": near_duplicates,
        "near_duplicate_count": near_duplicate_count,
        "overlong_docs": overlong,
        "overlong_doc_count": overlong_doc_count,
        "empty_docs": empty_docs,
        "script_mix": {
            "docs_with_cjk": cjk_docs,
            "ascii_heavy_docs": ascii_heavy_docs,
        },
        "content_mix": {
            key: {
                "docs": count,
                "ratio": (count / sampled_docs) if sampled_docs else 0.0,
            }
            for key, count in content_counts.items()
        },
        "low_quality_templates": {
            "docs": low_quality_template_count,
            "ratio": (low_quality_template_count / sampled_docs) if sampled_docs else 0.0,
            "examples": low_quality_templates,
        },
        "reserved_token_strings": {
            "docs": reserved_token_string_count,
            "ratio": (reserved_token_string_count / sampled_docs) if sampled_docs else 0.0,
            "examples": reserved_token_strings,
        },
        "unicode_format_controls": {
            "documents": unicode_documents,
            "total_findings": sum(unicode_counts.values()),
            "blocked_documents": unicode_blocked_documents,
            "counts_by_codepoint": dict(sorted(unicode_counts.items())),
            "examples": unicode_examples,
        },
        "content_safety": {
            "docs": content_safety_doc_count,
            "ratio": (content_safety_doc_count / sampled_docs) if sampled_docs else 0.0,
            "high_risk_docs": high_risk_content_safety_doc_count,
            "additional_pii_docs": other_blocked_content_safety_doc_count,
            "high_risk_ratio": (
                high_risk_content_safety_doc_count / sampled_docs if sampled_docs else 0.0
            ),
            "counts_by_category": dict(sorted(content_safety_by_category.items())),
            "counts_by_severity": dict(sorted(content_safety_by_severity.items())),
            "examples": content_safety_examples,
        },
        "semantic_poisoning_screen": {
            "sampling": "seeded_reservoir_of_audited_document_prefixes",
            "seed": 0,
            "max_documents": poisoning_prefix_limit,
            "max_chars_per_document": poisoning_max_chars,
            **{
                key: value
                for key, value in detect_semantic_poisoning(poisoning_prefixes).items()
                if key not in {"clusters", "trigger_findings"}
            },
        },
        "data_value": {
            "heuristic_contract": "diagnostic_only_not_a_measured_model_quality_gain",
            "structured_docs": structured_doc_count,
            "structured_ratio": (structured_doc_count / sampled_docs) if sampled_docs else 0.0,
            "code_like_docs": code_like_doc_count,
            "code_like_ratio": (code_like_doc_count / sampled_docs) if sampled_docs else 0.0,
            "minified_code_like_docs": minified_code_like_doc_count,
            "minified_code_like_ratio": (
                minified_code_like_doc_count / sampled_docs if sampled_docs else 0.0
            ),
            "mean_information_density": (
                information_density_sum / sampled_docs if sampled_docs else None
            ),
            "mean_char_entropy": char_entropy_sum / sampled_docs if sampled_docs else None,
            "mean_repeated_line_ratio": (
                repeated_line_ratio_sum / sampled_docs if sampled_docs else None
            ),
            "mean_language_mix": {
                key: value / sampled_docs for key, value in sorted(language_mix_sums.items())
            }
            if sampled_docs
            else {},
            "low_value_flags": dict(sorted(data_value_flag_counts.items())),
            "examples": data_value_examples,
        },
        "tokenizer_compression": {
            "tokens": token_count,
            "content_bucket_basis": "whole_document_heuristic",
            "tokens_by_content": dict(sorted(tokens_by_content.items())),
            "token_share_by_content": {
                bucket: count / token_count for bucket, count in sorted(tokens_by_content.items())
            } if token_count else {},
            "chars_per_token": (tokenized_chars / token_count) if token_count else None,
            "bytes_per_token": (tokenized_bytes / token_count) if token_count else None,
        },
        "benchmark_contamination": benchmark_contamination,
        "benchmark_contamination_count": benchmark_contamination_count,
        "benchmark_near_contamination": benchmark_near_contamination,
        "benchmark_near_contamination_count": benchmark_near_contamination_count,
        "char_count": lengths.summary(),
        "char_count_scope": "integrity_scan",
        "char_count_quantiles": "exact-to-100000-log2-overflow",
        "estimated_memory_bytes": estimated_memory_bytes,
        "_rows": rows,
        "_exact_doc_leaks": exact_doc_leaks,
        "_exact_doc_leak_count": exact_doc_leak_count,
        "_normalized_doc_leaks": normalized_doc_leaks,
        "_normalized_doc_leak_count": normalized_doc_leak_count,
    }


def leakage_between(train_report, val_report, *, near_duplicate_hamming=12):
    train_by_doc = {row["doc_hash"]: row for row in train_report["_rows"]}
    train_by_normalized = {row["normalized_hash"]: row for row in train_report["_rows"]}
    train_by_prefix = {row["prefix_hash"]: row for row in train_report["_rows"]}
    train_near = SimhashIndex()
    for row in train_report["_rows"]:
        value = int(row["simhash64"], 16) if row.get("simhash64") else None
        train_near.add(value, row)
    exact = val_report.get("_exact_doc_leaks")
    normalized = val_report.get("_normalized_doc_leaks")
    exact_is_full_integrity_scope = exact is not None and normalized is not None
    exact = list(exact or [])
    normalized = list(normalized or [])
    exact_count = int(val_report.get("_exact_doc_leak_count", len(exact)))
    normalized_count = int(val_report.get("_normalized_doc_leak_count", len(normalized)))
    prefix = []
    prefix_count = 0
    near = []
    near_count = 0
    for row in val_report["_rows"]:
        if not exact_is_full_integrity_scope:
            train_row = train_by_doc.get(row["doc_hash"])
            if train_row:
                exact_count += 1
                if len(exact) < MAX_REPORTED_EXAMPLES:
                    exact.append(
                        {
                            "train_source": train_row["source"],
                            "val_source": row["source"],
                            "doc_hash": row["doc_hash"],
                        }
                    )
            normalized_train_row = train_by_normalized.get(row["normalized_hash"])
            if normalized_train_row and normalized_train_row["doc_hash"] != row["doc_hash"]:
                normalized_count += 1
                if len(normalized) < MAX_REPORTED_EXAMPLES:
                    normalized.append(
                        {
                            "train_source": normalized_train_row["source"],
                            "val_source": row["source"],
                            "normalized_hash": row["normalized_hash"],
                        }
                    )
        train_prefix = train_by_prefix.get(row["prefix_hash"])
        if train_prefix and train_prefix["doc_hash"] != row["doc_hash"]:
            prefix_count += 1
            if len(prefix) < MAX_REPORTED_EXAMPLES:
                prefix.append(
                    {
                        "train_source": train_prefix["source"],
                        "val_source": row["source"],
                        "prefix_hash": row["prefix_hash"],
                    }
                )
        value = int(row["simhash64"], 16) if row.get("simhash64") else None
        match = train_near.nearest(
            value,
            max_distance=near_duplicate_hamming,
            accept=lambda payload, current_doc_hash=row["doc_hash"], current_normalized_hash=row["normalized_hash"], current_shingles=row["shingle_hashes"]: (
                payload["doc_hash"] != current_doc_hash
                and payload["normalized_hash"] != current_normalized_hash
                and shingle_jaccard_sets(
                    current_shingles,
                    payload["shingle_hashes"],
                )
                >= NEAR_DUPLICATE_JACCARD
            ),
        )
        if match is not None:
            near_count += 1
            distance, train_row = match
            if len(near) < MAX_REPORTED_EXAMPLES:
                near.append(
                    {
                        "train_source": train_row["source"],
                        "val_source": row["source"],
                        "hamming_distance": distance,
                    }
                )
    return {
        "document_identity_semantics": ("exact_or_normalized_only_disjoint_document_union"),
        "exact_doc_leaks": exact,
        "exact_doc_leak_count": exact_count,
        "normalized_doc_leaks": normalized,
        "normalized_doc_leak_count": normalized_count,
        "prefix_leaks": prefix,
        "prefix_leak_count": prefix_count,
        "near_duplicate_leaks": near,
        "near_duplicate_leak_count": near_count,
    }


def split_quality_gate(split_report):
    """Convert sampled quality ratios into explicit, reproducible blockers."""
    sampled_docs = split_report["sampled_docs"]
    exact_duplicate_docs = split_report.get(
        "duplicate_doc_count",
        len(split_report["duplicate_docs"]),
    )
    normalized_only_duplicate_docs = split_report.get(
        "normalized_duplicate_count",
        len(split_report["normalized_duplicates"]),
    )
    # ExactHashIndex.record deliberately emits normalized duplicates only when
    # the raw-document digest differs. These are disjoint document identities,
    # so their sum is the union count rather than a double count.
    duplicate_docs = exact_duplicate_docs + normalized_only_duplicate_docs
    duplicate_ratio = duplicate_docs / sampled_docs if sampled_docs else 0.0
    low_quality_docs = split_report["low_quality_templates"]["docs"]
    low_quality_ratio = low_quality_docs / sampled_docs if sampled_docs else 0.0
    reserved_token_docs = split_report["reserved_token_strings"]["docs"]
    high_risk_content_docs = split_report["content_safety"]["high_risk_docs"]
    additional_pii_docs = split_report["content_safety"]["additional_pii_docs"]
    unicode_blocked_docs = split_report["unicode_format_controls"]["blocked_documents"]
    duplicate_blocked = duplicate_docs > 0 and duplicate_ratio >= MAX_WITHIN_SPLIT_DUPLICATE_RATIO
    low_quality_blocked = (
        low_quality_docs > 0 and low_quality_ratio >= MAX_LOW_QUALITY_TEMPLATE_RATIO
    )
    blocking_issue_count = (
        split_report["empty_docs"]
        + reserved_token_docs
        + high_risk_content_docs
        + additional_pii_docs
        + unicode_blocked_docs
        + (duplicate_docs if duplicate_blocked else 0)
        + (low_quality_docs if low_quality_blocked else 0)
    )
    return {
        "ok": blocking_issue_count == 0,
        "blocking_issue_count": blocking_issue_count,
        "empty_docs_blocked": split_report["empty_docs"] > 0,
        "within_split_duplicates": duplicate_docs,
        "within_split_exact_duplicates": exact_duplicate_docs,
        "within_split_normalized_only_duplicates": normalized_only_duplicate_docs,
        "within_split_duplicate_identity_semantics": (
            "exact_or_normalized_only_disjoint_document_union"
        ),
        "within_split_duplicate_sampled_docs": sampled_docs,
        "within_split_duplicate_ratio": duplicate_ratio,
        "within_split_duplicate_ratio_limit": MAX_WITHIN_SPLIT_DUPLICATE_RATIO,
        "within_split_duplicates_blocked": duplicate_blocked,
        "low_quality_template_docs": low_quality_docs,
        "low_quality_template_ratio": low_quality_ratio,
        "low_quality_template_ratio_limit": MAX_LOW_QUALITY_TEMPLATE_RATIO,
        "low_quality_templates_blocked": low_quality_blocked,
        "reserved_token_string_docs": reserved_token_docs,
        "reserved_token_strings_blocked": reserved_token_docs > 0,
        "unicode_format_control_blocked_docs": unicode_blocked_docs,
        "content_safety_docs": split_report["content_safety"]["docs"],
        "content_safety_high_risk_docs": high_risk_content_docs,
        "content_safety_additional_pii_docs": additional_pii_docs,
        "content_safety_high_risk_blocked": high_risk_content_docs > 0,
    }


def build_audit_report(
    data_dir,
    *,
    max_train_shards=16,
    max_row_groups_per_shard=4,
    max_docs_per_split=10000,
    max_chars_per_doc=20000,
    prefix_chars=512,
    tokenizer=None,
    tokenizer_fingerprint_value=None,
    benchmark_files=None,
    near_duplicate_hamming=12,
    allow_partial_corpus=False,
    max_audit_memory_bytes=DEFAULT_MAX_AUDIT_MEMORY_BYTES,
    max_similarity_docs_per_split=DEFAULT_MAX_SIMILARITY_DOCS_PER_SPLIT,
    row_batch_size=DEFAULT_AUDIT_ROW_BATCH_SIZE,
    exact_index_dir=None,
):
    if (
        isinstance(max_audit_memory_bytes, bool)
        or not isinstance(max_audit_memory_bytes, int)
        or max_audit_memory_bytes < 2
    ):
        raise ValueError("max_audit_memory_bytes must be an integer >= 2")
    if (
        isinstance(max_similarity_docs_per_split, bool)
        or not isinstance(max_similarity_docs_per_split, int)
        or max_similarity_docs_per_split < 0
    ):
        raise ValueError("max_similarity_docs_per_split must be a non-negative integer")
    if (
        isinstance(row_batch_size, bool)
        or not isinstance(row_batch_size, int)
        or row_batch_size < 1
    ):
        raise ValueError("row_batch_size must be a positive integer")
    parquet_paths = list_parquet_files(data_dir=data_dir)
    split_paths = load_parquet_split_paths(data_dir, parquet_paths=parquet_paths)
    splits = {Path(path).name: split for split, paths in split_paths.items() for path in paths}
    fingerprint_root = data_dir
    data_fingerprint, fingerprint_entries = fingerprint_parquet_files(
        parquet_paths,
        root=fingerprint_root,
        splits=splits,
    )
    custom_corpus_identity = validate_pretrain_text_parquet_manifest(
        fingerprint_root,
        parquet_paths=parquet_paths,
        fingerprint_entries=fingerprint_entries,
    )
    fim_manifest = (
        custom_corpus_identity.get("fim") if isinstance(custom_corpus_identity, dict) else None
    )
    allow_fim_tokens = bool(isinstance(fim_manifest, dict) and fim_manifest.get("enabled"))
    reserved_token_re = NON_FIM_RESERVED_TOKEN_RE if allow_fim_tokens else RESERVED_TOKEN_RE
    (
        benchmark_fingerprint,
        benchmark_fingerprint_entries,
        benchmark_snapshots,
    ) = snapshot_benchmark_files(benchmark_files)
    (
        benchmark_hashes,
        benchmark_simhash_index,
        benchmark_reference_count,
    ) = load_benchmark_references(benchmark_snapshots)
    train_paths = split_paths["train"]
    val_paths = split_paths["val"]
    actual_shard_indices = sorted(
        int(Path(path).stem.removeprefix("shard_")) for path in parquet_paths
    )
    expected_shard_indices = set(range(MAX_SHARD + 1))
    missing_shard_indices = sorted(expected_shard_indices - set(actual_shard_indices))
    official_corpus_complete = (
        not missing_shard_indices and len(actual_shard_indices) == MAX_SHARD + 1
    )
    authenticated_custom_corpus = custom_corpus_identity is not None
    # The historical shard_00000..06542 convention proves layout completeness,
    # not provenance. Without a publisher revision/hash root in the repository,
    # only a content-authenticated manifest can make a corpus training-eligible.
    production_corpus_authenticated = is_production_authenticated_custom_corpus(
        custom_corpus_identity
    )
    # Both explicitly declared splits receive the same similarity cap and memory budget.
    train_memory_budget = max(1, max_audit_memory_bytes // 2)
    val_memory_budget = max(1, max_audit_memory_bytes - train_memory_budget)
    exact_index = ExactHashIndex(exact_index_dir)
    try:
        train_report = audit_split(
            "train",
            train_paths,
            max_shards=max_train_shards,
            max_row_groups_per_shard=max_row_groups_per_shard,
            max_docs=max_docs_per_split,
            max_chars_per_doc=max_chars_per_doc,
            prefix_chars=prefix_chars,
            tokenizer=tokenizer,
            benchmark_hashes=benchmark_hashes,
            benchmark_simhash_index=benchmark_simhash_index,
            near_duplicate_hamming=near_duplicate_hamming,
            max_audit_memory_bytes=train_memory_budget,
            max_similarity_docs=max_similarity_docs_per_split,
            row_batch_size=row_batch_size,
            exact_index=exact_index,
            reserved_token_re=reserved_token_re,
        )
        val_report = audit_split(
            "val",
            val_paths,
            max_shards=0,
            max_row_groups_per_shard=max_row_groups_per_shard,
            max_docs=max_docs_per_split,
            max_chars_per_doc=max_chars_per_doc,
            prefix_chars=prefix_chars,
            tokenizer=tokenizer,
            benchmark_hashes=benchmark_hashes,
            benchmark_simhash_index=benchmark_simhash_index,
            near_duplicate_hamming=near_duplicate_hamming,
            max_audit_memory_bytes=val_memory_budget,
            max_similarity_docs=max_similarity_docs_per_split,
            row_batch_size=row_batch_size,
            exact_index=exact_index,
            reserved_token_re=reserved_token_re,
        )
    finally:
        exact_index.close()
    leakage = leakage_between(
        train_report, val_report, near_duplicate_hamming=near_duplicate_hamming
    )
    train_quality_gate = split_quality_gate(train_report)
    val_quality_gate = split_quality_gate(val_report)
    train_report["quality_gate"] = train_quality_gate
    val_report["quality_gate"] = val_quality_gate
    blocking_issues = (
        train_report["invalid_records"]
        + val_report["invalid_records"]
        + leakage["exact_doc_leak_count"]
        + leakage["normalized_doc_leak_count"]
        + leakage["near_duplicate_leak_count"]
        + train_report["benchmark_contamination_count"]
        + val_report["benchmark_contamination_count"]
        + train_report["benchmark_near_contamination_count"]
        + val_report["benchmark_near_contamination_count"]
        + int(train_report["sampled_docs"] == 0)
        + int(val_report["sampled_docs"] == 0)
        + int(train_report["sampled_docs"] > 0 and not train_report["similarity_sample_complete"])
        + int(val_report["sampled_docs"] > 0 and not val_report["similarity_sample_complete"])
        + train_quality_gate["blocking_issue_count"]
        + val_quality_gate["blocking_issue_count"]
        + int(not production_corpus_authenticated and not allow_partial_corpus)
    )
    warning_count = (
        train_report["duplicate_doc_count"]
        + val_report["duplicate_doc_count"]
        + train_report["duplicate_prefix_count"]
        + val_report["duplicate_prefix_count"]
        + train_report["normalized_duplicate_count"]
        + val_report["normalized_duplicate_count"]
        + train_report["near_duplicate_count"]
        + val_report["near_duplicate_count"]
        + train_report["overlong_doc_count"]
        + val_report["overlong_doc_count"]
        + leakage["prefix_leak_count"]
        + train_report["empty_docs"]
        + val_report["empty_docs"]
        + train_report["low_quality_templates"]["docs"]
        + val_report["low_quality_templates"]["docs"]
        + train_report["reserved_token_strings"]["docs"]
        + val_report["reserved_token_strings"]["docs"]
        + train_report["content_safety"]["high_risk_docs"]
        + val_report["content_safety"]["high_risk_docs"]
        + train_report["content_safety"]["additional_pii_docs"]
        + val_report["content_safety"]["additional_pii_docs"]
        + train_report["unicode_format_controls"]["blocked_documents"]
        + val_report["unicode_format_controls"]["blocked_documents"]
    )
    integrity_full_scan = (
        max_train_shards <= 0 and max_row_groups_per_shard <= 0 and max_docs_per_split <= 0
    )
    similarity_covers_integrity_scope = bool(
        train_report["similarity_full_scan"] and val_report["similarity_full_scan"]
    )
    similarity_full_scan = bool(integrity_full_scan and similarity_covers_integrity_scope)
    similarity_evidence_verified = bool(
        train_report["sampled_docs"] > 0
        and val_report["sampled_docs"] > 0
        and train_report["similarity_sample_complete"]
        and val_report["similarity_sample_complete"]
    )
    report = {
        "schema": AUDIT_SCHEMA,
        "ok": blocking_issues == 0,
        "blocking_issue_count": blocking_issues,
        "warning_count": warning_count,
        "data_dir": str(data_dir),
        "data_fingerprint": data_fingerprint,
        "data_fingerprint_algorithm": "sha256-relative-path-split-content-v2",
        "data_fingerprint_file_count": len(fingerprint_entries),
        "data_fingerprint_files": fingerprint_entries,
        "corpus_layout": {
            "official_complete": official_corpus_complete,
            "official_identity_verified": False,
            "authenticated_custom": authenticated_custom_corpus,
            "production_authenticated": production_corpus_authenticated,
            "kind": (
                "climbmix_layout_unverified"
                if official_corpus_complete and not authenticated_custom_corpus
                else "authenticated_custom"
                if production_corpus_authenticated
                else "unauthenticated_partial"
            ),
            "allow_partial_corpus": bool(allow_partial_corpus),
            "expected_shards": MAX_SHARD + 1,
            "actual_shards": len(actual_shard_indices),
            "missing_shard_count": len(missing_shard_indices),
            "missing_shard_examples": missing_shard_indices[:100],
            "custom_manifest": custom_corpus_identity,
        },
        "tokenizer_fingerprint": tokenizer_fingerprint_value,
        "benchmark_reference_count": benchmark_reference_count,
        "benchmark_contamination_checked": benchmark_reference_count > 0,
        "benchmark_fingerprint": benchmark_fingerprint,
        "benchmark_fingerprint_algorithm": "sha256-relative-path-content-v1",
        "benchmark_fingerprint_files": benchmark_fingerprint_entries,
        # Formal P0 verification must be able to replay benchmark-contamination
        # scans, not merely trust a self-fingerprinted summary.  Keep the
        # portable relative-path fingerprint above and separately record the
        # concrete, stable source snapshot used by this audit.
        "benchmark_replay_files": sorted(
            [
                {
                    "relative_path": snapshot["relative_path"],
                    "path": snapshot["identity"]["path"],
                    "bytes": snapshot["identity"]["bytes"],
                    "sha256": snapshot["identity"]["sha256"],
                }
                for snapshot in benchmark_snapshots
            ],
            key=lambda item: item["relative_path"],
        ),
        "normalized_leakage_checked": True,
        "normalized_leakage_full_scan": integrity_full_scan,
        "duplicate_and_leakage_scope": (
            "full_corpus" if integrity_full_scan else "integrity_sample"
        ),
        "exact_benchmark_contamination_scope": "integrity_scan",
        "near_benchmark_contamination_scope": (
            "integrity_scan" if similarity_full_scan else "deterministic_similarity_sample"
        ),
        "near_duplicate_scope": (
            "full_corpus" if similarity_full_scan else "deterministic_similarity_sample"
        ),
        "normalization": "NFC+casefold+whitespace-collapse",
        "near_duplicate_hamming_threshold": near_duplicate_hamming,
        "audit_memory": {
            "limit_bytes": max_audit_memory_bytes,
            "estimated_bytes": (
                train_report["estimated_memory_bytes"] + val_report["estimated_memory_bytes"]
            ),
            "train_limit_bytes": train_memory_budget,
            "val_limit_bytes": val_memory_budget,
            "retains_full_document_text": False,
        },
        "audit_policy": {
            "schema": "nanochat.pretrain_data_audit_policy.v2",
            "unicode_format_control_policy": UNICODE_POLICY_VERSION,
            "max_train_shards": max_train_shards,
            "max_row_groups_per_shard": max_row_groups_per_shard,
            "max_docs_per_split": max_docs_per_split,
            "max_chars_per_doc": max_chars_per_doc,
            "prefix_chars": prefix_chars,
            "near_duplicate_hamming": near_duplicate_hamming,
            "near_duplicate_jaccard": NEAR_DUPLICATE_JACCARD,
            "simhash_bits": SIMHASH_BITS,
            "simhash_bands": DEFAULT_SIMHASH_BANDS,
            "within_split_duplicate_ratio_limit": MAX_WITHIN_SPLIT_DUPLICATE_RATIO,
            "low_quality_template_ratio_limit": MAX_LOW_QUALITY_TEMPLATE_RATIO,
            "allow_partial_corpus": bool(allow_partial_corpus),
            "max_audit_memory_bytes": max_audit_memory_bytes,
            "max_similarity_docs_per_split": max_similarity_docs_per_split,
            "row_batch_size": row_batch_size,
            "normalization": "NFC+casefold+whitespace-collapse",
            "reserved_token_policy": (
                "authenticated_manifest_allows_fim_tokens"
                if allow_fim_tokens
                else "reject_all_reserved_tokens"
            ),
            "content_safety_scanner": "nanochat.data_safety.scan_text_safety.v1",
            "content_safety_blocking_severities": list(BLOCKING_SEVERITIES),
            "content_safety_blocking_categories": list(BLOCKING_CATEGORIES),
            "low_quality_template_policy": "nanochat.pretrain_low_quality_template.v1",
            "benchmark_reference_parser": "nanochat.pretrain_benchmark_records.v1",
        },
        "audit_scope": {
            "integrity_full_scan": integrity_full_scan,
            "exact_and_normalized_full_scan": integrity_full_scan,
            "similarity_full_scan": similarity_full_scan,
            "similarity_covers_integrity_scope": similarity_covers_integrity_scope,
            "max_train_shards": max_train_shards,
            "max_row_groups_per_shard": max_row_groups_per_shard,
            "max_docs_per_split": max_docs_per_split,
            "max_similarity_docs_per_split": max_similarity_docs_per_split,
            "row_batch_size": row_batch_size,
            "exact_index_backend": "temporary-sqlite",
        },
        "train": strip_private_rows(train_report),
        "val": strip_private_rows(val_report),
        "leakage": leakage,
    }
    final_parquet_paths = list_parquet_files(data_dir=data_dir)
    if load_parquet_split_paths(data_dir, parquet_paths=final_parquet_paths) != split_paths:
        raise RuntimeError("pretrain train/val paths changed during audit; refusing report")
    final_data_fingerprint, final_fingerprint_entries = fingerprint_parquet_files(
        final_parquet_paths,
        root=fingerprint_root,
        splits=splits,
    )
    if (
        final_data_fingerprint != data_fingerprint
        or final_fingerprint_entries != fingerprint_entries
    ):
        raise RuntimeError("pretrain parquet corpus changed during audit; refusing report")
    final_custom_corpus_identity = validate_pretrain_text_parquet_manifest(
        fingerprint_root,
        parquet_paths=final_parquet_paths,
        fingerprint_entries=final_fingerprint_entries,
    )
    if final_custom_corpus_identity != custom_corpus_identity:
        raise RuntimeError("custom pretrain manifest changed during audit; refusing report")
    for snapshot in benchmark_snapshots:
        require_unchanged_file_snapshot(
            snapshot["path"],
            snapshot["identity"],
        )
    report["similarity_evidence_verified"] = similarity_evidence_verified
    report["full_integrity_evidence_verified"] = integrity_full_scan
    report["full_similarity_evidence_verified"] = similarity_full_scan
    report["full_audit_evidence_verified"] = bool(
        integrity_full_scan and similarity_full_scan and similarity_evidence_verified
    )
    report["tokenizer_training_eligible"] = bool(
        report["ok"]
        and integrity_full_scan
        and similarity_full_scan
        and similarity_evidence_verified
        and near_duplicate_hamming >= FORMAL_MIN_NEAR_DUPLICATE_HAMMING
        and report["benchmark_contamination_checked"]
        and report["benchmark_fingerprint"]
        and report["normalized_leakage_checked"]
        and production_corpus_authenticated
    )
    report["report_fingerprint"] = canonical_report_fingerprint(report)
    return report


def validate_prior_full_audit(
    prior,
    current_report,
    prior_path,
    *,
    prior_sha256,
):
    """Validate reusable tokenizer-independent full-corpus evidence."""
    prior_path = Path(prior_path)
    if not isinstance(prior, dict):
        raise ValueError(f"{prior_path}: prior audit must be a JSON object")
    if prior.get("schema") != AUDIT_SCHEMA:
        raise ValueError(f"{prior_path}: expected schema {AUDIT_SCHEMA}")
    validate_report_fingerprint(prior)
    if (
        prior.get("ok") is not True
        or prior.get("blocking_issue_count") != 0
        or prior.get("audit_scope", {}).get("integrity_full_scan") is not True
        or prior.get("audit_scope", {}).get("similarity_full_scan") is not True
        or prior.get("full_audit_evidence_verified") is not True
    ):
        raise ValueError(f"{prior_path}: prior audit must be a successful full scan")
    prior_layout = prior.get("corpus_layout", {})
    if prior_layout.get("production_authenticated") is not True:
        raise ValueError(f"{prior_path}: prior audit has no content-authenticated corpus manifest")
    if prior.get("full_integrity_evidence_verified") is False:
        raise ValueError(f"{prior_path}: prior audit lacks full integrity evidence")
    if prior.get("full_similarity_evidence_verified") is not True:
        raise ValueError(f"{prior_path}: prior audit lacks full-corpus similarity evidence")
    if prior.get("normalized_leakage_full_scan") is False:
        raise ValueError(f"{prior_path}: prior audit sampled normalized leakage")
    if prior.get("similarity_evidence_verified") is False:
        raise ValueError(f"{prior_path}: prior audit lacks complete similarity-sample evidence")
    if prior.get("data_fingerprint_algorithm") != "sha256-relative-path-split-content-v2":
        raise ValueError(f"{prior_path}: prior audit has an unsupported data fingerprint algorithm")
    prior_data_entries = prior.get("data_fingerprint_files")
    if not isinstance(prior_data_entries, list):
        raise ValueError(f"{prior_path}: prior audit is missing data fingerprint records")
    if content_file_set_fingerprint_from_entries(prior_data_entries) != prior.get(
        "data_fingerprint"
    ):
        raise ValueError(f"{prior_path}: prior audit data fingerprint records do not match")
    if prior.get("data_fingerprint") != current_report.get("data_fingerprint"):
        raise ValueError(f"{prior_path}: prior audit data fingerprint differs from current corpus")
    if (
        not prior.get("benchmark_contamination_checked")
        or prior.get("benchmark_reference_count", 0) < 1
    ):
        raise ValueError(f"{prior_path}: prior audit has no benchmark contamination evidence")
    if prior.get("benchmark_fingerprint_algorithm") != current_report.get(
        "benchmark_fingerprint_algorithm"
    ):
        raise ValueError(f"{prior_path}: prior audit benchmark fingerprint algorithm differs")
    if prior.get("benchmark_fingerprint") != current_report.get("benchmark_fingerprint"):
        raise ValueError(f"{prior_path}: prior audit benchmark fingerprint differs")
    prior_benchmark_entries = prior.get("benchmark_fingerprint_files")
    if not isinstance(prior_benchmark_entries, list) or not prior_benchmark_entries:
        raise ValueError(f"{prior_path}: prior audit is missing benchmark fingerprint records")
    if benchmark_file_set_fingerprint_from_entries(prior_benchmark_entries) != prior.get(
        "benchmark_fingerprint"
    ):
        raise ValueError(f"{prior_path}: prior audit benchmark fingerprint records do not match")
    if prior.get("normalized_leakage_checked") is not True:
        raise ValueError(f"{prior_path}: prior audit predates normalized train/val leakage checks")
    if prior.get("normalization") != current_report.get("normalization"):
        raise ValueError(f"{prior_path}: prior audit normalization contract differs")
    if prior.get("tokenizer_training_eligible") is not True:
        raise ValueError(f"{prior_path}: prior audit is not tokenizer-training eligible")
    # tokenizer_fingerprint is intentionally not compared: corpus/benchmark
    # evidence is reusable when qualifying a newly-trained candidate.
    return {
        "path": str(prior_path),
        "sha256": prior_sha256,
        "report_fingerprint": prior["report_fingerprint"],
        "data_fingerprint": prior["data_fingerprint"],
        "benchmark_fingerprint": prior["benchmark_fingerprint"],
    }


def load_prior_full_audit_snapshot(prior_path, current_report):
    """Load, validate, and digest one immutable prior-audit byte snapshot."""
    prior_path = Path(prior_path)
    prior_bytes, prior_identity = stable_file_snapshot(prior_path)
    prior = strict_json_loads(prior_bytes, source=prior_path)
    summary = validate_prior_full_audit(
        prior,
        current_report,
        prior_path,
        prior_sha256=prior_identity["sha256"],
    )
    summary["path"] = prior_identity["path"]
    return summary, prior_identity


def _preflight_cli_paths(args):
    """Reject input/output aliases and destructive report publication early."""
    if not args.output:
        return
    data_dir = Path(args.data_dir).expanduser()
    paths = {
        "data directory": data_dir,
        "report output": args.output,
    }
    if data_dir.is_dir():
        for index, path in enumerate(sorted(data_dir.iterdir())):
            if path.is_file():
                paths[f"data input file {index}"] = path
    if args.tokenizer_dir:
        tokenizer_dir = Path(args.tokenizer_dir).expanduser()
        paths["tokenizer directory"] = tokenizer_dir
        if tokenizer_dir.is_dir():
            for index, path in enumerate(sorted(tokenizer_dir.iterdir())):
                if path.is_file():
                    paths[f"tokenizer input file {index}"] = path
    for index, path in enumerate(args.benchmark_file):
        paths[f"benchmark input {index}"] = path
    if args.prior_full_audit:
        paths["prior full audit input"] = args.prior_full_audit
    if args.exact_index_dir:
        paths["exact index directory"] = args.exact_index_dir
    ensure_distinct_paths(paths)
    validate_output_target(args.output, overwrite=args.overwrite)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Audit pretraining parquet data quality and sampled train/val leakage"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="parquet shard directory",
    )
    parser.add_argument(
        "--max-train-shards",
        type=int,
        default=16,
        help="deterministically sample this many train shards; <=0 scans all",
    )
    parser.add_argument(
        "--max-row-groups-per-shard",
        type=int,
        default=4,
        help="row groups read per shard; <=0 scans all",
    )
    parser.add_argument(
        "--max-docs-per-split",
        type=int,
        default=10000,
        help="documents sampled per split; <=0 scans all selected row groups",
    )
    parser.add_argument(
        "--max-similarity-docs-per-split",
        type=int,
        default=None,
        help=(
            "deterministic documents retained for duplicate/leakage indexes per split; "
            "sample mode defaults to 10000, 0 retains all, and full mode always retains all"
        ),
    )
    parser.add_argument(
        "--row-batch-size",
        type=int,
        default=DEFAULT_AUDIT_ROW_BATCH_SIZE,
        help="Arrow rows read per bounded batch",
    )
    parser.add_argument(
        "--exact-index-dir",
        default="",
        help=(
            "existing directory for the temporary disk-backed exact/normalized hash index; "
            "default uses NANOCHAT_BASE_DIR/tmp/pretrain_data_audit"
        ),
    )
    parser.add_argument(
        "--max-chars-per-doc",
        type=int,
        default=20000,
        help="warn when a document exceeds this many characters",
    )
    parser.add_argument(
        "--prefix-chars",
        type=int,
        default=512,
        help="prefix length used for near-duplicate/leakage hashes",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=str,
        default="",
        help="optional tokenizer sidecar directory for actual compression metrics",
    )
    parser.add_argument(
        "--benchmark-file",
        action="append",
        default=[],
        help=(
            "strict .json/.jsonl or UTF-8 .txt benchmark examples used for "
            "contamination checks; repeatable"
        ),
    )
    parser.add_argument(
        "--audit-mode",
        choices=["sample", "full"],
        default="sample",
        help="full scans every shard/row group/document; sample uses the explicit limits",
    )
    parser.add_argument(
        "--near-duplicate-hamming",
        type=int,
        default=12,
        help="maximum 64-bit SimHash distance before >=0.80 shingle-Jaccard confirmation",
    )
    parser.add_argument(
        "--max-audit-memory-gib",
        type=float,
        default=4.0,
        help="fail before estimated in-memory audit indexes exceed this many GiB",
    )
    parser.add_argument(
        "--p0",
        action="store_true",
        help="require tokenizer, benchmark references, and full-scan evidence for a P0 run",
    )
    parser.add_argument(
        "--prior-full-audit",
        default="",
        help="previous successful full audit for the same content fingerprint; permits sampled per-run P0 checks",
    )
    parser.add_argument(
        "--allow-partial-corpus",
        action="store_true",
        help="audit a fixture/subset without blocking on missing official shards; never training-eligible",
    )
    parser.add_argument("--output", type=str, default="", help="write JSON report to this path")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing report atomically"
    )
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    parser.add_argument(
        "--allow-issues",
        action="store_true",
        help="explicitly return success despite blocking issues (report remains ok=false)",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.max_chars_per_doc < 1:
        parser.error("--max-chars-per-doc must be positive")
    if args.prefix_chars < 1:
        parser.error("--prefix-chars must be positive")
    try:
        args.max_similarity_docs_per_split = resolve_similarity_docs_limit(
            args.audit_mode,
            args.max_similarity_docs_per_split,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.row_batch_size < 1:
        parser.error("--row-batch-size must be positive")
    if args.exact_index_dir and not Path(args.exact_index_dir).is_dir():
        parser.error("--exact-index-dir must be an existing directory")
    if not 0 <= args.near_duplicate_hamming <= 15:
        parser.error("--near-duplicate-hamming must be in [0, 15]")
    if not math.isfinite(args.max_audit_memory_gib) or args.max_audit_memory_gib <= 0:
        parser.error("--max-audit-memory-gib must be finite and positive")
    if args.p0 and not args.tokenizer_dir:
        parser.error("--p0 requires --tokenizer-dir for actual compression/fingerprint evidence")
    if args.p0 and not args.benchmark_file:
        parser.error("--p0 requires at least one --benchmark-file")
    if args.p0 and args.allow_partial_corpus:
        parser.error("--p0 cannot be combined with --allow-partial-corpus")
    try:
        _preflight_cli_paths(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.audit_mode == "full":
        args.max_train_shards = 0
        args.max_row_groups_per_shard = 0
        args.max_docs_per_split = 0
    tokenizer = load_tokenizer_from_dir(args.tokenizer_dir)[0] if args.tokenizer_dir else None
    tokenizer_fingerprint_value = tokenizer.semantic_fingerprint if tokenizer is not None else None
    if tokenizer is not None and not isinstance(tokenizer_fingerprint_value, str):
        raise RuntimeError("loaded tokenizer has no authenticated semantic fingerprint")
    report = build_audit_report(
        data_dir=args.data_dir,
        max_train_shards=args.max_train_shards,
        max_row_groups_per_shard=args.max_row_groups_per_shard,
        max_docs_per_split=args.max_docs_per_split,
        max_chars_per_doc=args.max_chars_per_doc,
        prefix_chars=args.prefix_chars,
        tokenizer=tokenizer,
        tokenizer_fingerprint_value=tokenizer_fingerprint_value,
        benchmark_files=args.benchmark_file,
        near_duplicate_hamming=args.near_duplicate_hamming,
        allow_partial_corpus=args.allow_partial_corpus,
        max_audit_memory_bytes=max(2, int(args.max_audit_memory_gib * 1024**3)),
        max_similarity_docs_per_split=args.max_similarity_docs_per_split,
        row_batch_size=args.row_batch_size,
        exact_index_dir=args.exact_index_dir or None,
    )
    full_integrity_evidence = report["audit_scope"]["integrity_full_scan"]
    full_similarity_evidence = report["audit_scope"]["similarity_full_scan"]
    prior_summary = None
    prior_snapshot_identity = None
    if args.prior_full_audit:
        prior_path = Path(args.prior_full_audit)
        try:
            prior_summary, prior_snapshot_identity = load_prior_full_audit_snapshot(
                prior_path,
                report,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        full_integrity_evidence = True
        full_similarity_evidence = True
    report["prior_full_audit"] = prior_summary
    report["full_integrity_evidence_verified"] = full_integrity_evidence
    report["full_similarity_evidence_verified"] = full_similarity_evidence
    report["full_audit_evidence_verified"] = bool(
        full_integrity_evidence
        and full_similarity_evidence
        and report.get("similarity_evidence_verified") is True
    )
    report["tokenizer_training_eligible"] = bool(
        report["ok"]
        and full_integrity_evidence
        and full_similarity_evidence
        and report.get("similarity_evidence_verified") is True
        and args.near_duplicate_hamming >= FORMAL_MIN_NEAR_DUPLICATE_HAMMING
        and report["benchmark_contamination_checked"]
        and report.get("benchmark_fingerprint")
        and report["normalized_leakage_checked"]
        and report.get("corpus_layout", {}).get("production_authenticated") is True
    )
    report["p0_eligible"] = bool(
        report["tokenizer_training_eligible"] and report["tokenizer_fingerprint"]
    )
    if args.p0 and not report["p0_eligible"]:
        report["ok"] = False
        report["blocking_issue_count"] += 1
        report.setdefault("p0_errors", []).append(
            "P0 requires a successful current full scan or matching --prior-full-audit"
        )
    if prior_snapshot_identity is not None:
        try:
            require_unchanged_file_snapshot(
                args.prior_full_audit,
                prior_snapshot_identity,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    try:
        (
            final_benchmark_fingerprint,
            final_benchmark_entries,
            _final_benchmark_snapshots,
        ) = snapshot_benchmark_files(args.benchmark_file)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if final_benchmark_fingerprint != report.get(
        "benchmark_fingerprint"
    ) or final_benchmark_entries != report.get("benchmark_fingerprint_files"):
        parser.error("benchmark inputs changed after the audit scan; refusing report publication")
    report["report_fingerprint"] = canonical_report_fingerprint(report)
    if args.output:
        atomic_write_json(
            args.output,
            report,
            pretty=args.pretty,
            overwrite=args.overwrite,
        )
    else:
        indent = 2 if args.pretty else None
        print(json.dumps(report, ensure_ascii=False, indent=indent, sort_keys=True))
    if not report["ok"]:
        print(
            f"pretrain data audit found {report['blocking_issue_count']} blocking issue(s)",
            file=sys.stderr,
        )
    return 1 if not report["ok"] and not args.allow_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
