"""Fail-closed document catalog and formal training-manifest contracts.

The catalog records document provenance and byte/token accounting without
embedding corpus text in the artifact.  Exact duplicate removal is deterministic
and first-seen.  The optional SimHash value is only a lexical candidate
signature: it is not semantic deduplication and never removes a document.

Benchmark contamination screening has three explicit levels:

* raw UTF-8 SHA-256 equality;
* normalized-text SHA-256 equality; and
* hashed character n-gram containment.

A frozen manifest is training-eligible only when all required metadata is
present, every training license is allow-listed, an authenticated tokenizer was
used for realized token counts, benchmark sources were screened, and no
blocking cross-split duplicate or contamination finding remains.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nanochat.data_quality.article_lineage import article_keys, record_metadata
from nanochat.fingerprints import (
    canonical_json_sha256,
    file_stat_identity,
    is_sha256_fingerprint,
    strict_json_loads,
)
from nanochat.data_quality.text_cleaning import normalize_nfc_casefold_key, normalize_pretrain_text

DATA_CATALOG_SCHEMA = "nanochat.data_catalog.v2"
TRAINING_MANIFEST_SCHEMA = "nanochat.training_data_manifest.v1"
DATA_CATALOG_JSON_SCHEMA_ID = "https://nanochat.local/schemas/data_catalog.v2.json"
TRAINING_MANIFEST_JSON_SCHEMA_ID = (
    "https://nanochat.local/schemas/training_data_manifest.v1.json"
)
LEXICAL_SIMHASH_ALGORITHM = "char_ngram_simhash64_v1"
LEXICAL_SHINGLE_JACCARD_ALGORITHM = "normalized_word_shingle_blake2b64_jaccard_v1"
HAN_SHINGLE_JACCARD_ALGORITHM = "han_char_prefix_or_simhash_jaccard_v1"
CONTAMINATION_NGRAM_ALGORITHM = "char_ngram_blake2b64_containment_v1"
LEXICAL_ONLY_CLAIM = "lexical_candidate_signature_only_not_semantic_dedup"
SNAPSHOT_VERIFICATION_SCHEMA = "nanochat.data_catalog_snapshot_verification.v1"
GOVERNANCE_CATALOG_BINDING_SCHEMA = "nanochat.governance_data_catalog_binding.v1"

_SAFE_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+@-]{0,255}\Z")
_SIMHASH_RE = re.compile(r"[0-9a-f]{16}\Z")
_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_DISALLOWED_LICENSE_LABELS = frozenset(
    {"", "unknown", "unlicensed", "none", "n/a", "na", "unspecified"}
)
_TRAINING_DOCUMENT_FIELDS = (
    "document_id",
    "location",
    "provenance",
    "license",
    "language",
    "domain",
    "split",
    "content_sha256",
    "normalized_sha256",
    "content_bytes",
    "normalized_bytes",
    "normalized_characters",
    "token_count",
)


DATA_CATALOG_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": DATA_CATALOG_JSON_SCHEMA_ID,
    "title": "nanochat document data catalog",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema",
        "schema_fingerprint",
        "mode",
        "frozen",
        "contracts",
        "sources",
        "benchmarks",
        "documents",
        "rejected_documents",
        "deduplication",
        "near_duplicates",
        "contamination",
        "realized_mix",
        "training_manifest",
        "catalog_fingerprint",
    ],
    "properties": {
        "schema": {"const": DATA_CATALOG_SCHEMA},
        "schema_fingerprint": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
        "mode": {"enum": ["diagnostic", "frozen"]},
        "frozen": {"type": "boolean"},
        "contracts": {"type": "object"},
        "sources": {"type": "array", "items": {"type": "object"}},
        "benchmarks": {"type": "array", "items": {"type": "object"}},
        "documents": {"type": "array", "items": {"type": "object"}},
        "rejected_documents": {"type": "array", "items": {"type": "object"}},
        "deduplication": {"type": "object"},
        "near_duplicates": {"type": "object"},
        "contamination": {"type": "object"},
        "realized_mix": {"type": "object"},
        "training_manifest": {"type": "object"},
        "catalog_fingerprint": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
    },
}

TRAINING_MANIFEST_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": TRAINING_MANIFEST_JSON_SCHEMA_ID,
    "title": "nanochat formal training data manifest",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema",
        "schema_fingerprint",
        "status",
        "formal_training_allowed",
        "blocking_issues",
        "corpus_fingerprint",
        "tokenizer_fingerprint",
        "training_splits",
        "allowed_licenses",
        "required_languages",
        "required_domains",
        "min_training_documents",
        "min_training_tokens",
        "source_snapshots",
        "benchmark_snapshots",
        "documents",
        "realized_mix",
        "manifest_fingerprint",
    ],
    "properties": {
        "schema": {"const": TRAINING_MANIFEST_SCHEMA},
        "schema_fingerprint": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
        "status": {"enum": ["eligible", "blocked"]},
        "formal_training_allowed": {"type": "boolean"},
        "blocking_issues": {"type": "array", "items": {"type": "object"}},
        "corpus_fingerprint": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
        "tokenizer_fingerprint": {
            "oneOf": [
                {"type": "null"},
                {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
            ]
        },
        "training_splits": {"type": "array", "items": {"type": "string"}},
        "allowed_licenses": {"type": "array", "items": {"type": "string"}},
        "required_languages": {"type": "array", "items": {"type": "string"}},
        "required_domains": {"type": "array", "items": {"type": "string"}},
        "min_training_documents": {"type": "integer", "minimum": 0},
        "min_training_tokens": {"type": "integer", "minimum": 0},
        "source_snapshots": {"type": "array", "items": {"type": "object"}},
        "benchmark_snapshots": {"type": "array", "items": {"type": "object"}},
        "documents": {"type": "array", "items": {"type": "object"}},
        "realized_mix": {"type": "object"},
        "manifest_fingerprint": {
            "type": "string",
            "pattern": "^sha256:[0-9a-f]{64}$",
        },
    },
}


@dataclass(frozen=True)
class CatalogSource:
    path: str | Path
    logical_path: str

    def __post_init__(self):
        _require_logical_path(self.logical_path, "source logical_path")


@dataclass(frozen=True)
class BenchmarkSource:
    name: str
    path: str | Path
    logical_path: str

    def __post_init__(self):
        _require_label(self.name, "benchmark name")
        _require_logical_path(self.logical_path, "benchmark logical_path")


@dataclass(frozen=True)
class CatalogFields:
    text: str = "text"
    document_id: str = "id"
    provenance: str = "provenance"
    license: str = "license"
    language: str = "language"
    domain: str = "domain"
    split: str = "split"

    def __post_init__(self):
        for name, value in vars(self).items():
            if not isinstance(value, str) or not value or any(not part for part in value.split(".")):
                raise ValueError(f"{name} field must be a non-empty dotted path")


@dataclass(frozen=True)
class CatalogPolicy:
    training_splits: tuple[str, ...] = ("train",)
    allowed_licenses: tuple[str, ...] = ()
    required_languages: tuple[str, ...] = ()
    required_domains: tuple[str, ...] = ()
    min_training_documents: int = 1
    min_training_tokens: int = 1
    near_duplicate_ngram_size: int = 5
    near_duplicate_simhash_hamming: int = 12
    near_duplicate_shingle_size: int = 5
    near_duplicate_jaccard_threshold: float = 0.80
    contamination_ngram_size: int = 13
    contamination_min_overlap: int = 8
    contamination_threshold: float = 0.80
    near_duplicate_confirmation_algorithm: str = HAN_SHINGLE_JACCARD_ALGORITHM

    def __post_init__(self):
        if self.near_duplicate_confirmation_algorithm not in (
            LEXICAL_SHINGLE_JACCARD_ALGORITHM, HAN_SHINGLE_JACCARD_ALGORITHM,
        ):
            raise ValueError("unsupported near-duplicate confirmation algorithm")
        if not self.training_splits:
            raise ValueError("training_splits must be non-empty")
        for value in self.training_splits:
            _require_label(value, "training split")
        if len(self.training_splits) != len(set(self.training_splits)):
            raise ValueError("training_splits cannot contain duplicates")
        for value in self.allowed_licenses:
            _require_metadata_text(value, "allowed license")
        normalized_licenses = [value.casefold() for value in self.allowed_licenses]
        if len(normalized_licenses) != len(set(normalized_licenses)):
            raise ValueError("allowed_licenses cannot contain case-insensitive duplicates")
        for field_name, values in (
            ("required_languages", self.required_languages),
            ("required_domains", self.required_domains),
        ):
            for value in values:
                _require_label(value, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"{field_name} cannot contain duplicates")
        for name, value in (
            ("min_training_documents", self.min_training_documents),
            ("min_training_tokens", self.min_training_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name, value in (
            ("near_duplicate_ngram_size", self.near_duplicate_ngram_size),
            ("near_duplicate_shingle_size", self.near_duplicate_shingle_size),
            ("contamination_ngram_size", self.contamination_ngram_size),
            ("contamination_min_overlap", self.contamination_min_overlap),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.near_duplicate_simhash_hamming, bool)
            or not isinstance(self.near_duplicate_simhash_hamming, int)
            or not 0 <= self.near_duplicate_simhash_hamming <= 64
        ):
            raise ValueError("near_duplicate_simhash_hamming must be an integer in [0, 64]")
        if (
            isinstance(self.near_duplicate_jaccard_threshold, bool)
            or not isinstance(self.near_duplicate_jaccard_threshold, (int, float))
            or not 0.0 < float(self.near_duplicate_jaccard_threshold) <= 1.0
        ):
            raise ValueError("near_duplicate_jaccard_threshold must be in (0, 1]")
        if (
            isinstance(self.contamination_threshold, bool)
            or not isinstance(self.contamination_threshold, (int, float))
            or not 0.0 < float(self.contamination_threshold) <= 1.0
        ):
            raise ValueError("contamination_threshold must be in (0, 1]")


class _StableJsonlReader:
    """Stream one regular JSONL file while authenticating the exact bytes read."""

    def __init__(self, path: str | Path, logical_path: str):
        lexical_path = Path(path).expanduser().absolute()
        if lexical_path.is_symlink():
            raise ValueError(f"input must not be a symbolic link: {lexical_path}")
        self.path = lexical_path.resolve(strict=True)
        self.logical_path = logical_path
        self._snapshot: dict[str, object] | None = None

    def __iter__(self):
        lexical_path = Path(self.path)
        digest = hashlib.sha256()
        byte_count = 0
        line_count = 0
        path_before = os.stat(lexical_path, follow_symlinks=False)
        with lexical_path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"input must be a regular file: {lexical_path}")
            for line_count, raw_line in enumerate(handle, start=1):
                digest.update(raw_line)
                byte_count += len(raw_line)
                yield line_count, raw_line
            after = os.fstat(handle.fileno())
        try:
            path_after = os.stat(lexical_path, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise RuntimeError(f"input changed while cataloging: {lexical_path}") from exc
        if (
            not stat.S_ISREG(path_after.st_mode)
            or file_stat_identity(path_before) != file_stat_identity(path_after)
            or file_stat_identity(before) != file_stat_identity(after)
            # Windows can expose a different ctime through a file descriptor.
            or file_stat_identity(after)[:4] != file_stat_identity(path_after)[:4]
            or (os.name != "nt" and after.st_ctime_ns != path_after.st_ctime_ns)
            or byte_count != after.st_size
        ):
            raise RuntimeError(f"input changed while cataloging: {lexical_path}")
        self._snapshot = {
            "logical_path": self.logical_path,
            "sha256": "sha256:" + digest.hexdigest(),
            "bytes": byte_count,
            "lines": line_count,
        }

    @property
    def snapshot(self):
        if self._snapshot is None:
            raise RuntimeError("JSONL reader was not fully consumed")
        return dict(self._snapshot)


def _lexical_absolute(path: str | Path) -> Path:
    return Path(os.path.abspath(os.fspath(Path(path).expanduser())))


def _reject_symlink_components(path: Path, *, label: str):
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError as exc:
            raise ValueError(f"{label} does not exist: {current}") from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"{label} must not contain symbolic links: {current}")


def _stable_read_bytes(path: str | Path, *, label: str) -> bytes:
    lexical_path = _lexical_absolute(path)
    _reject_symlink_components(lexical_path, label=label)
    resolved = lexical_path.resolve(strict=True)
    chunks = []
    byte_count = 0
    with resolved.open("rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} must be a regular file: {resolved}")
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            byte_count += len(chunk)
        after = os.fstat(handle.fileno())
    try:
        path_after = os.stat(resolved, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{label} changed while reading: {resolved}") from exc
    if (
        not stat.S_ISREG(path_after.st_mode)
        or file_stat_identity(before) != file_stat_identity(after)
        or file_stat_identity(after) != file_stat_identity(path_after)
        or byte_count != after.st_size
    ):
        raise RuntimeError(f"{label} changed while reading: {resolved}")
    return b"".join(chunks)


def _require_logical_path(value, name):
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or value.startswith(("/", "\\"))
    ):
        raise ValueError(f"{name} must be a non-empty relative path")
    parts = value.replace("\\", "/").split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"{name} must be a normalized relative path")
    return "/".join(parts)


def _require_label(value, name):
    if not isinstance(value, str) or _SAFE_LABEL_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must match {_SAFE_LABEL_RE.pattern!r}")
    return value


def _require_metadata_text(value, name, *, max_chars=512):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    value = value.strip()
    if len(value) > max_chars or any(ord(char) < 32 for char in value):
        raise ValueError(f"{name} must be at most {max_chars} printable characters")
    return value


def _field(record, dotted_path, *, source):
    value = record
    for part in dotted_path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"{source}: missing field {dotted_path!r}")
        value = value[part]
    return value


def _provenance(value, *, source):
    if isinstance(value, str):
        return {"source": _require_metadata_text(value, f"{source}.provenance")}
    if not isinstance(value, Mapping):
        raise ValueError(f"{source}.provenance must be text or an object")
    normalized = dict(value)
    provenance_source = normalized.get("source")
    normalized["source"] = _require_metadata_text(
        provenance_source,
        f"{source}.provenance.source",
    )
    # The JSONL parser has already established finite, JSON-safe values.  Hash
    # the object now to catch unusual objects supplied through the Python API.
    canonical_json_sha256(normalized, ensure_ascii=False)
    return normalized


def _sha256_bytes(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def lexical_char_ngrams(text: str, width: int) -> frozenset[str]:
    """Return deterministic normalized character n-grams for lexical screening."""
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("character n-gram width must be a positive integer")
    key = normalize_nfc_casefold_key(text)
    if not key:
        return frozenset()
    if len(key) <= width:
        return frozenset({key})
    return frozenset(key[index : index + width] for index in range(len(key) - width + 1))


def _ngram_hash(ngram: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(
            ngram.encode("utf-8"),
            digest_size=8,
            person=b"nc-catalog-v1",
        ).digest(),
        "big",
    )


def hashed_char_ngrams(text: str, width: int) -> frozenset[int]:
    return frozenset(_ngram_hash(ngram) for ngram in lexical_char_ngrams(text, width))


def lexical_simhash64(text: str, *, ngram_size=5) -> str:
    """Return a lexical SimHash candidate signature, never a semantic label."""
    return simhash64_from_hashes(hashed_char_ngrams(text, ngram_size))


def simhash64_from_hashes(hashes) -> str:
    """Build the catalog's SimHash from an existing hashed shingle set."""
    if not hashes:
        return "0000000000000000"
    weights = [0] * 64
    for value in hashes:
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    signature = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            signature |= 1 << bit
    return f"{signature:016x}"


def normalized_word_shingles(text: str, *, width=5) -> frozenset[int]:
    """Return deterministic punctuation-insensitive word-shingle hashes."""
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("word-shingle width must be a positive integer")
    key = normalize_nfc_casefold_key(text)
    tokens = re.findall(r"\w+", key, flags=re.UNICODE)
    if not tokens:
        tokens = [key]
    effective_width = min(width, len(tokens))
    shingles = {
        "\0".join(tokens[index : index + effective_width])
        for index in range(len(tokens) - effective_width + 1)
    }
    return frozenset(
        int.from_bytes(
            hashlib.blake2b(
                shingle.encode("utf-8"),
                digest_size=8,
                person=b"nc-word-jacc-v1",
            ).digest(),
            "big",
        )
        for shingle in shingles
    )


def _jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 1.0


def _jaccard_prefix(shingles: frozenset[int], threshold: float) -> list[int]:
    # With a common token order, pairs meeting the threshold must share a
    # prefix token. Rounding down keeps the candidate filter conservative.
    return sorted(shingles)[: len(shingles) - int(threshold * len(shingles)) + 1]


class _HammingBKTree:
    """Deterministic exact radius search over 64-bit SimHash signatures."""

    def __init__(self):
        self.nodes: list[dict[str, Any]] = []

    def add(self, value: int, record_index: int) -> None:
        if not self.nodes:
            self.nodes.append({"value": value, "records": [record_index], "children": {}})
            return
        node_index = 0
        while True:
            node = self.nodes[node_index]
            distance = (value ^ int(node["value"])).bit_count()
            if distance == 0:
                node["records"].append(record_index)
                return
            children = node["children"]
            child_index = children.get(distance)
            if child_index is None:
                children[distance] = len(self.nodes)
                self.nodes.append(
                    {"value": value, "records": [record_index], "children": {}}
                )
                return
            node_index = int(child_index)

    def query(self, value: int, radius: int) -> list[tuple[int, int]]:
        if not self.nodes:
            return []
        matches = []
        stack = [0]
        while stack:
            node = self.nodes[stack.pop()]
            distance = (value ^ int(node["value"])).bit_count()
            if distance <= radius:
                matches.extend((int(index), distance) for index in node["records"])
            lower = distance - radius
            upper = distance + radius
            children = node["children"]
            for edge in sorted(children, reverse=True):
                if lower <= edge <= upper:
                    stack.append(int(children[edge]))
        return matches


def _parse_json_line(raw_line: bytes, *, source: str):
    if not raw_line.strip():
        raise ValueError(f"{source}: blank JSONL lines are not allowed")
    payload = strict_json_loads(raw_line, source=source)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{source}: row must be a JSON object")
    return payload


def _benchmark_index(
    benchmark_sources: Sequence[BenchmarkSource],
    *,
    text_field: str,
    ngram_size: int,
):
    records = {}
    raw_exact = defaultdict(list)
    normalized_exact = defaultdict(list)
    inverted = defaultdict(list)
    snapshots = []
    rejected = []
    for benchmark in benchmark_sources:
        reader = _StableJsonlReader(benchmark.path, benchmark.logical_path)
        for line_number, raw_line in reader:
            source = f"{benchmark.logical_path}:{line_number}"
            try:
                row = _parse_json_line(raw_line, source=source)
                text = _field(row, text_field, source=source)
                if not isinstance(text, str):
                    raise ValueError(f"{source}: benchmark text must be a string")
                normalized = normalize_pretrain_text(text)
                benchmark_id = row.get("id", f"line-{line_number}")
                benchmark_id = _require_metadata_text(
                    benchmark_id, f"{source}.id", max_chars=512
                )
                key = f"{benchmark.name}:{benchmark_id}"
                if key in records:
                    raise ValueError(f"{source}: duplicate benchmark id {key!r}")
                raw_hash = _sha256_bytes(text.encode("utf-8"))
                normalized_hash = _sha256_bytes(normalized.encode("utf-8"))
                ngrams = hashed_char_ngrams(normalized, ngram_size)
                record = {
                    "benchmark": benchmark.name,
                    "benchmark_id": benchmark_id,
                    "location": {
                        "logical_path": benchmark.logical_path,
                        "line": line_number,
                    },
                    "content_sha256": raw_hash,
                    "normalized_sha256": normalized_hash,
                    "ngram_count": len(ngrams),
                }
                records[key] = record
                raw_exact[raw_hash].append(key)
                normalized_exact[normalized_hash].append(key)
                for ngram in ngrams:
                    inverted[ngram].append(key)
            except (KeyError, TypeError, ValueError) as exc:
                rejected.append({"location": source, "error": str(exc)})
        snapshots.append({"name": benchmark.name, **reader.snapshot})
    return {
        "records": records,
        "raw_exact": raw_exact,
        "normalized_exact": normalized_exact,
        "inverted": inverted,
        "snapshots": snapshots,
        "rejected": rejected,
    }


def _contamination_matches(
    *,
    content_hash: str,
    normalized_hash: str,
    normalized_text: str,
    index,
    policy: CatalogPolicy,
):
    matches = {}
    for key in index["raw_exact"].get(content_hash, ()):
        matches[key] = {"match_type": "raw_exact", "overlap_ngrams": None}
    for key in index["normalized_exact"].get(normalized_hash, ()):
        matches.setdefault(
            key,
            {"match_type": "normalized_exact", "overlap_ngrams": None},
        )
    document_ngrams = hashed_char_ngrams(normalized_text, policy.contamination_ngram_size)
    overlap_counts = Counter(
        key for ngram in document_ngrams for key in index["inverted"].get(ngram, ())
    )
    for key, overlap in overlap_counts.items():
        benchmark_record = index["records"][key]
        benchmark_count = int(benchmark_record["ngram_count"])
        if benchmark_count < policy.contamination_min_overlap:
            continue
        containment = overlap / benchmark_count
        union = len(document_ngrams) + benchmark_count - overlap
        jaccard = overlap / union if union else 0.0
        if (
            overlap >= policy.contamination_min_overlap
            and containment >= float(policy.contamination_threshold)
        ):
            matches.setdefault(
                key,
                {
                    "match_type": "character_ngram_containment",
                    "overlap_ngrams": overlap,
                    "benchmark_containment": containment,
                    "jaccard": jaccard,
                },
            )
    output = []
    for key in sorted(matches):
        benchmark = index["records"][key]
        output.append(
            {
                "benchmark": benchmark["benchmark"],
                "benchmark_id": benchmark["benchmark_id"],
                "benchmark_normalized_sha256": benchmark["normalized_sha256"],
                **matches[key],
            }
        )
    return output


def _empty_counts():
    return {
        "rows": 0,
        "content_bytes": 0,
        "normalized_bytes": 0,
        "normalized_characters": 0,
        "tokens": 0,
        "token_counts_complete": True,
    }


def _add_counts(counts, document):
    counts["rows"] += 1
    counts["content_bytes"] += int(document["content_bytes"])
    counts["normalized_bytes"] += int(document["normalized_bytes"])
    counts["normalized_characters"] += int(document["normalized_characters"])
    token_count = document["token_count"]
    if token_count is None:
        counts["token_counts_complete"] = False
    else:
        counts["tokens"] += int(token_count)


def _finish_counts(counts, overall):
    result = dict(counts)
    for field in ("rows", "content_bytes", "normalized_bytes", "tokens"):
        denominator = overall[field]
        result[field + "_fraction"] = (counts[field] / denominator) if denominator else None
    if not counts["token_counts_complete"]:
        result["tokens"] = None
        result["tokens_fraction"] = None
    return result


def realized_mix(documents):
    """Aggregate realized row/byte/token shares over admitted documents."""
    dimensions = {
        "split": defaultdict(_empty_counts),
        "language": defaultdict(_empty_counts),
        "domain": defaultdict(_empty_counts),
        "license": defaultdict(_empty_counts),
    }
    overall = _empty_counts()
    for document in documents:
        _add_counts(overall, document)
        for dimension in dimensions:
            _add_counts(dimensions[dimension][document[dimension]], document)
    finished_overall = _finish_counts(overall, overall)
    return {
        "overall": finished_overall,
        **{
            "by_" + dimension: {
                key: _finish_counts(counts, overall)
                for key, counts in sorted(values.items())
            }
            for dimension, values in dimensions.items()
        },
    }


def _fingerprint_without(payload, field):
    value = dict(payload)
    value.pop(field, None)
    return canonical_json_sha256(value, ensure_ascii=False)


def _training_document(document):
    result = {key: document[key] for key in _TRAINING_DOCUMENT_FIELDS}
    if "metadata" in document:
        result["metadata"] = document["metadata"]
    return result


def _blocking_issue(code, detail, **context):
    return {"code": code, "detail": detail, **context}


def build_data_catalog(
    sources: Sequence[CatalogSource],
    *,
    benchmark_sources: Sequence[BenchmarkSource] = (),
    fields: CatalogFields | None = None,
    benchmark_text_field: str = "text",
    policy: CatalogPolicy | None = None,
    token_counter: Callable[[str], int] | None = None,
    tokenizer_fingerprint: str | None = None,
    frozen: bool = False,
):
    """Build a deterministic document catalog and candidate training manifest."""
    fields = CatalogFields() if fields is None else fields
    policy = CatalogPolicy() if policy is None else policy
    if not isinstance(fields, CatalogFields) or not isinstance(policy, CatalogPolicy):
        raise TypeError("fields and policy must use CatalogFields/CatalogPolicy")
    if not sources:
        raise ValueError("at least one catalog source is required")
    if len({source.logical_path for source in sources}) != len(sources):
        raise ValueError("catalog source logical paths must be unique")
    benchmark_names = [source.name for source in benchmark_sources]
    if len(benchmark_names) != len(set(benchmark_names)):
        raise ValueError("benchmark names must be unique")
    logical_paths = [source.logical_path for source in sources] + [
        source.logical_path for source in benchmark_sources
    ]
    if len(logical_paths) != len(set(logical_paths)):
        raise ValueError("source and benchmark logical paths must be unique")
    physical_paths = [
        str(Path(source.path).expanduser().resolve(strict=True))
        for source in (*sources, *benchmark_sources)
    ]
    if len(physical_paths) != len(set(physical_paths)):
        raise ValueError("source and benchmark physical paths must be unique")
    if token_counter is not None and not callable(token_counter):
        raise TypeError("token_counter must be callable or None")
    if tokenizer_fingerprint is not None and not is_sha256_fingerprint(tokenizer_fingerprint):
        raise ValueError("tokenizer_fingerprint must be a prefixed SHA-256")
    if (token_counter is None) != (tokenizer_fingerprint is None):
        raise ValueError("token_counter and tokenizer_fingerprint must be supplied together")
    if (
        not isinstance(benchmark_text_field, str)
        or not benchmark_text_field
        or any(not part for part in benchmark_text_field.split("."))
    ):
        raise ValueError("benchmark_text_field must be a non-empty dotted path")

    benchmark_index = _benchmark_index(
        benchmark_sources,
        text_field=benchmark_text_field,
        ngram_size=policy.contamination_ngram_size,
    )
    documents = []
    rejected = []
    source_snapshots = []
    first_by_normalized_hash = {}
    first_by_document_id = {}
    first_by_article = {}
    dedup_counts = Counter()
    near_tree = _HammingBKTree()
    near_records = []
    han_prefix_index = defaultdict(lambda: defaultdict(list))
    use_han_shingles = policy.near_duplicate_confirmation_algorithm == HAN_SHINGLE_JACCARD_ALGORITHM
    cross_split_near_duplicates = []
    blocking = []
    allowed_licenses = {value.casefold() for value in policy.allowed_licenses}
    training_splits = set(policy.training_splits)

    for catalog_source in sources:
        reader = _StableJsonlReader(catalog_source.path, catalog_source.logical_path)
        for line_number, raw_line in reader:
            location = {
                "logical_path": catalog_source.logical_path,
                "line": line_number,
            }
            source_name = f"{catalog_source.logical_path}:{line_number}"
            try:
                row = _parse_json_line(raw_line, source=source_name)
                text = _field(row, fields.text, source=source_name)
                if not isinstance(text, str):
                    raise ValueError(f"{source_name}: text field must be a string")
                normalized = normalize_pretrain_text(text)
                document_id = _require_metadata_text(
                    _field(row, fields.document_id, source=source_name),
                    f"{source_name}.document_id",
                    max_chars=512,
                )
                provenance = _provenance(
                    _field(row, fields.provenance, source=source_name),
                    source=source_name,
                )
                license_name = _require_metadata_text(
                    _field(row, fields.license, source=source_name),
                    f"{source_name}.license",
                )
                if license_name.casefold() in _DISALLOWED_LICENSE_LABELS:
                    raise ValueError(f"{source_name}.license is not an actionable license label")
                language = _require_label(
                    _field(row, fields.language, source=source_name),
                    f"{source_name}.language",
                )
                domain = _require_label(
                    _field(row, fields.domain, source=source_name),
                    f"{source_name}.domain",
                )
                split = _require_label(
                    _field(row, fields.split, source=source_name),
                    f"{source_name}.split",
                )
                metadata = record_metadata(row, source=source_name)
                keys = article_keys(metadata, source=source_name)
                for key in sorted(keys):
                    previous_split, previous_location = first_by_article.setdefault(key, (split, location))
                    if previous_split != split:
                        blocking.append(_blocking_issue(
                            "cross_split_source_group",
                            "original article identity occurs in different splits",
                            location=location,
                            first_location=previous_location,
                            identity=list(key),
                        ))
                if document_id in first_by_document_id:
                    previous = first_by_document_id[document_id]
                    raise ValueError(
                        f"{source_name}: duplicate document id {document_id!r}; "
                        f"first seen at {previous['logical_path']}:{previous['line']}"
                    )

                content_bytes = text.encode("utf-8")
                normalized_bytes = normalized.encode("utf-8")
                content_hash = _sha256_bytes(content_bytes)
                normalized_hash = _sha256_bytes(normalized_bytes)
                token_count = None
                if token_counter is not None:
                    token_count = token_counter(normalized)
                    if (
                        isinstance(token_count, bool)
                        or not isinstance(token_count, int)
                        or token_count < 1
                    ):
                        raise ValueError(f"{source_name}: token_counter must return a positive int")
                document = {
                    "document_id": document_id,
                    "location": location,
                    "provenance": provenance,
                    "license": license_name,
                    "language": language,
                    "domain": domain,
                    "split": split,
                    "content_sha256": content_hash,
                    "normalized_sha256": normalized_hash,
                    "content_bytes": len(content_bytes),
                    "normalized_bytes": len(normalized_bytes),
                    "normalized_characters": len(normalized),
                    "token_count": token_count,
                    "near_duplicate_signatures": {
                        LEXICAL_SIMHASH_ALGORITHM: {
                            "value": lexical_simhash64(
                                normalized,
                                ngram_size=policy.near_duplicate_ngram_size,
                            ),
                            "ngram_size": policy.near_duplicate_ngram_size,
                            "claim": LEXICAL_ONLY_CLAIM,
                        }
                    },
                    "contamination_matches": [],
                    "admission": {"status": "admitted"},
                    **({"metadata": metadata} if metadata else {}),
                }
                first_by_document_id[document_id] = location
                canonical = first_by_normalized_hash.get(normalized_hash)
                if canonical is not None:
                    duplicate_kind = (
                        "raw_exact"
                        if content_hash == canonical["content_sha256"]
                        else "normalized_exact"
                    )
                    document["admission"] = {
                        "status": "duplicate_removed",
                        "kind": duplicate_kind,
                        "canonical_document_id": canonical["document_id"],
                    }
                    dedup_counts[duplicate_kind] += 1
                    if split != canonical["split"]:
                        blocking.append(
                            _blocking_issue(
                                "cross_split_exact_duplicate",
                                "normalized-identical content occurs in different splits",
                                document_id=document_id,
                                canonical_document_id=canonical["document_id"],
                                split=split,
                                canonical_split=canonical["split"],
                            )
                        )
                    conflicting = [
                        key
                        for key in ("license", "language", "domain")
                        if document[key] != canonical[key]
                    ]
                    if conflicting:
                        blocking.append(
                            _blocking_issue(
                                "duplicate_metadata_conflict",
                                "exact duplicate has conflicting governance metadata",
                                document_id=document_id,
                                canonical_document_id=canonical["document_id"],
                                fields=conflicting,
                            )
                        )
                else:
                    first_by_normalized_hash[normalized_hash] = document
                    signature_value = int(
                        document["near_duplicate_signatures"][LEXICAL_SIMHASH_ALGORITHM]["value"],
                        16,
                    )
                    shingles = normalized_word_shingles(
                        normalized,
                        width=policy.near_duplicate_shingle_size,
                    )
                    han_shingles = (
                        hashed_char_ngrams(normalized, policy.near_duplicate_shingle_size)
                        if use_han_shingles and _HAN_RE.search(normalized) else frozenset()
                    )
                    han_prefix = _jaccard_prefix(han_shingles, policy.near_duplicate_jaccard_threshold)
                    candidates = dict(near_tree.query(
                        signature_value,
                        policy.near_duplicate_simhash_hamming,
                    ))
                    if han_prefix:
                        prefix_matches = {
                            index
                            for token in han_prefix
                            for previous_split, indices in han_prefix_index.get(token, {}).items()
                            if previous_split != split
                            for index in indices
                        }
                        for index in sorted(prefix_matches - candidates.keys()):
                            previous_signature = near_records[index]["signature"]
                            candidates[index] = (signature_value ^ previous_signature).bit_count()
                    for previous_index, hamming_distance in candidates.items():
                        previous = near_records[previous_index]
                        if previous["split"] == split:
                            continue
                        if han_shingles and previous["han_shingles"]:
                            metric = "han_char_shingle_jaccard"
                            similarity = _jaccard(previous["han_shingles"], han_shingles)
                        else:
                            metric = "word_shingle_jaccard"
                            similarity = _jaccard(previous["shingles"], shingles)
                        if similarity < float(policy.near_duplicate_jaccard_threshold):
                            continue
                        finding = {
                            "left_document_id": previous["document_id"],
                            "left_split": previous["split"],
                            "left_normalized_sha256": previous["normalized_sha256"],
                            "right_document_id": document_id,
                            "right_split": split,
                            "right_normalized_sha256": normalized_hash,
                            "simhash_hamming": hamming_distance,
                            metric: similarity,
                        }
                        cross_split_near_duplicates.append(finding)
                        blocking.append(
                            _blocking_issue(
                                "cross_split_near_duplicate",
                                "lexically near-identical content occurs in different splits",
                                **finding,
                            )
                        )
                    near_records.append(
                        {
                            "document_id": document_id,
                            "split": split,
                            "normalized_sha256": normalized_hash,
                            "shingles": shingles,
                            "han_shingles": han_shingles,
                            "signature": signature_value,
                        }
                    )
                    near_tree.add(signature_value, len(near_records) - 1)
                    for token in han_prefix:
                        han_prefix_index[token][split].append(len(near_records) - 1)
                    document["contamination_matches"] = _contamination_matches(
                        content_hash=content_hash,
                        normalized_hash=normalized_hash,
                        normalized_text=normalized,
                        index=benchmark_index,
                        policy=policy,
                    )
                    if split in training_splits and document["contamination_matches"]:
                        blocking.append(
                            _blocking_issue(
                                "benchmark_contamination",
                                "training document matched benchmark content",
                                document_id=document_id,
                                matches=document["contamination_matches"],
                            )
                        )
                    if split in training_splits and license_name.casefold() not in allowed_licenses:
                        blocking.append(
                            _blocking_issue(
                                "license_not_allowlisted",
                                "training document license is not in the explicit allowlist",
                                document_id=document_id,
                                license=license_name,
                            )
                        )
                documents.append(document)
            except (KeyError, TypeError, ValueError) as exc:
                rejected.append({"location": location, "error": str(exc)})
                blocking.append(
                    _blocking_issue(
                        "invalid_document",
                        "document failed the catalog contract",
                        location=location,
                        error=str(exc),
                    )
                )
        source_snapshots.append(reader.snapshot)

    admitted = [document for document in documents if document["admission"]["status"] == "admitted"]
    training_documents = [document for document in admitted if document["split"] in training_splits]
    if not training_documents:
        blocking.append(_blocking_issue("empty_training_set", "no admitted training documents"))
    validation_documents = [document for document in admitted if document["split"] == "val"]
    if not validation_documents:
        blocking.append(_blocking_issue("empty_validation_set", "no admitted explicit validation documents"))
    if "val" in training_splits:
        blocking.append(_blocking_issue("validation_in_training_splits", "validation cannot be a training split"))
    for split, split_documents in (("train", training_documents), ("val", validation_documents)):
        missing_lineage = [
            document["location"] for document in split_documents
            if not article_keys(document.get("metadata", {}), source=document["location"])
        ]
        if missing_lineage:
            blocking.append(_blocking_issue(
                "lineage_missing", "formal training requires original article identity",
                split=split, count=len(missing_lineage), examples=missing_lineage[:20],
            ))
    realized_languages = {document["language"] for document in training_documents}
    missing_languages = sorted(set(policy.required_languages) - realized_languages)
    if missing_languages:
        blocking.append(
            _blocking_issue(
                "required_languages_missing",
                "training data is missing one or more policy-required languages",
                missing=missing_languages,
                realized=sorted(realized_languages),
            )
        )
    realized_domains = {document["domain"] for document in training_documents}
    missing_domains = sorted(set(policy.required_domains) - realized_domains)
    if missing_domains:
        blocking.append(
            _blocking_issue(
                "required_domains_missing",
                "training data is missing one or more policy-required domains",
                missing=missing_domains,
                realized=sorted(realized_domains),
            )
        )
    if len(training_documents) < policy.min_training_documents:
        blocking.append(
            _blocking_issue(
                "min_training_documents_not_met",
                "admitted training-document count is below the policy minimum",
                required=policy.min_training_documents,
                realized=len(training_documents),
            )
        )
    if token_counter is not None:
        realized_tokens = sum(int(document["token_count"]) for document in training_documents)
        if realized_tokens < policy.min_training_tokens:
            blocking.append(
                _blocking_issue(
                    "min_training_tokens_not_met",
                    "realized training-token count is below the policy minimum",
                    required=policy.min_training_tokens,
                    realized=realized_tokens,
                )
            )
    if token_counter is None:
        blocking.append(
            _blocking_issue(
                "tokenizer_required",
                "formal training requires realized token counts from an authenticated tokenizer",
            )
        )
    if not benchmark_sources:
        blocking.append(
            _blocking_issue(
                "benchmark_sources_required",
                "formal training requires at least one benchmark contamination source",
            )
        )
    populated_benchmarks = {
        record["benchmark"] for record in benchmark_index["records"].values()
    }
    empty_benchmarks = sorted(
        source.name for source in benchmark_sources if source.name not in populated_benchmarks
    )
    if empty_benchmarks:
        blocking.append(
            _blocking_issue(
                "empty_benchmark_sources",
                "every benchmark source must contain at least one valid record",
                benchmarks=empty_benchmarks,
            )
        )
    if benchmark_index["rejected"]:
        blocking.append(
            _blocking_issue(
                "invalid_benchmark_records",
                "one or more benchmark records failed validation",
                count=len(benchmark_index["rejected"]),
            )
        )
    if not policy.allowed_licenses:
        blocking.append(
            _blocking_issue(
                "license_allowlist_required",
                "formal training requires an explicit license allowlist",
            )
        )
    if not policy.required_languages:
        blocking.append(
            _blocking_issue(
                "required_languages_policy_missing",
                "formal training requires an explicit required-language coverage policy",
            )
        )
    if not policy.required_domains:
        blocking.append(
            _blocking_issue(
                "required_domains_policy_missing",
                "formal training requires an explicit required-domain coverage policy",
            )
        )

    # Preserve first occurrence of identical issue payloads without hiding
    # separate document-specific findings.
    unique_blocking = []
    seen_issues = set()
    for issue in blocking:
        fingerprint = canonical_json_sha256(issue, ensure_ascii=False)
        if fingerprint not in seen_issues:
            seen_issues.add(fingerprint)
            unique_blocking.append(issue)
    blocking = unique_blocking

    corpus_identity = {
        "schema": "nanochat.cataloged_corpus_identity.v1",
        "sources": source_snapshots,
        "documents": [_training_document(document) for document in training_documents],
    }
    corpus_fingerprint = canonical_json_sha256(corpus_identity, ensure_ascii=False)
    training_mix = realized_mix(training_documents)
    schema_fingerprint = canonical_json_sha256(
        TRAINING_MANIFEST_JSON_SCHEMA,
        ensure_ascii=False,
    )
    manifest = {
        "schema": TRAINING_MANIFEST_SCHEMA,
        "schema_fingerprint": schema_fingerprint,
        "status": "blocked" if blocking else "eligible",
        "formal_training_allowed": not blocking,
        "blocking_issues": blocking,
        "corpus_fingerprint": corpus_fingerprint,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "training_splits": list(policy.training_splits),
        "allowed_licenses": list(policy.allowed_licenses),
        "required_languages": list(policy.required_languages),
        "required_domains": list(policy.required_domains),
        "min_training_documents": policy.min_training_documents,
        "min_training_tokens": policy.min_training_tokens,
        "source_snapshots": source_snapshots,
        "benchmark_snapshots": benchmark_index["snapshots"],
        "documents": corpus_identity["documents"],
        "realized_mix": training_mix,
    }
    manifest["manifest_fingerprint"] = _fingerprint_without(manifest, "manifest_fingerprint")

    catalog = {
        "schema": DATA_CATALOG_SCHEMA,
        "schema_fingerprint": canonical_json_sha256(
            DATA_CATALOG_JSON_SCHEMA,
            ensure_ascii=False,
        ),
        "mode": "frozen" if frozen else "diagnostic",
        "frozen": bool(frozen),
        "contracts": {
            "exact_deduplication": "first_seen_normalized_sha256_v1",
            "near_duplicate_signature": {
                "algorithm": LEXICAL_SIMHASH_ALGORITHM,
                "ngram_size": policy.near_duplicate_ngram_size,
                "candidate_hamming_threshold": policy.near_duplicate_simhash_hamming,
                "confirmation_algorithm": policy.near_duplicate_confirmation_algorithm,
                "confirmation_shingle_size": policy.near_duplicate_shingle_size,
                "confirmation_jaccard_threshold": float(
                    policy.near_duplicate_jaccard_threshold
                ),
                "claim": LEXICAL_ONLY_CLAIM,
                "automatic_removal": False,
            },
            "field_mapping": {
                "text": fields.text,
                "document_id": fields.document_id,
                "provenance": fields.provenance,
                "license": fields.license,
                "language": fields.language,
                "domain": fields.domain,
                "split": fields.split,
            },
            "benchmark_contamination": {
                "exact": ["raw_sha256", "normalized_sha256"],
                "benchmark_text_field": benchmark_text_field,
                "ngram_algorithm": CONTAMINATION_NGRAM_ALGORITHM,
                "ngram_size": policy.contamination_ngram_size,
                "minimum_overlap": policy.contamination_min_overlap,
                "benchmark_containment_threshold": float(policy.contamination_threshold),
                "claim": "lexical_contamination_screen_not_semantic_overlap_proof",
            },
            "training_admission_policy": {
                "training_splits": list(policy.training_splits),
                "allowed_licenses": list(policy.allowed_licenses),
                "required_languages": list(policy.required_languages),
                "required_domains": list(policy.required_domains),
                "min_training_documents": policy.min_training_documents,
                "min_training_tokens": policy.min_training_tokens,
            },
        },
        "sources": source_snapshots,
        "benchmarks": benchmark_index["snapshots"],
        "documents": documents,
        "rejected_documents": rejected,
        "deduplication": {
            "input_valid_documents": len(documents),
            "admitted_documents": len(admitted),
            "duplicates_removed": sum(dedup_counts.values()),
            "by_kind": dict(sorted(dedup_counts.items())),
        },
        "near_duplicates": {
            "candidate_algorithm": LEXICAL_SIMHASH_ALGORITHM,
            "candidate_hamming_threshold": policy.near_duplicate_simhash_hamming,
            "confirmation_algorithm": policy.near_duplicate_confirmation_algorithm,
            "confirmation_shingle_size": policy.near_duplicate_shingle_size,
            "confirmation_jaccard_threshold": float(
                policy.near_duplicate_jaccard_threshold
            ),
            "cross_split_confirmed_count": len(cross_split_near_duplicates),
            "cross_split_confirmed": cross_split_near_duplicates,
        },
        "contamination": {
            "benchmark_records": len(benchmark_index["records"]),
            "rejected_benchmark_records": benchmark_index["rejected"],
            "matched_admitted_documents": sum(
                bool(document["contamination_matches"]) for document in admitted
            ),
            "matched_training_documents": sum(
                bool(document["contamination_matches"]) for document in training_documents
            ),
        },
        "realized_mix": {
            "admitted": realized_mix(admitted),
            "training": training_mix,
        },
        "training_manifest": manifest,
    }
    catalog["catalog_fingerprint"] = _fingerprint_without(catalog, "catalog_fingerprint")
    validate_data_catalog(catalog)
    return catalog


def _require_nonnegative_int(value, name, *, positive=False):
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a {qualifier} integer")


def _validate_snapshot(snapshot, *, benchmark=False):
    if not isinstance(snapshot, Mapping):
        raise ValueError("source snapshots must be objects")
    expected = {"logical_path", "sha256", "bytes", "lines"}
    if benchmark:
        expected.add("name")
    if set(snapshot) != expected:
        raise ValueError(f"source snapshot fields mismatch: {sorted(snapshot)}")
    _require_logical_path(snapshot["logical_path"], "snapshot logical_path")
    if benchmark:
        _require_label(snapshot["name"], "benchmark snapshot name")
    if not is_sha256_fingerprint(snapshot["sha256"]):
        raise ValueError("source snapshot sha256 is invalid")
    _require_nonnegative_int(snapshot["bytes"], "source snapshot bytes")
    _require_nonnegative_int(snapshot["lines"], "source snapshot lines")


def _validate_manifest_document(document):
    if not isinstance(document, Mapping) or (set(document) - {"metadata"}) != set(_TRAINING_DOCUMENT_FIELDS):
        raise ValueError("training-manifest document fields mismatch")
    record_metadata(document, source="catalog document")
    _require_metadata_text(document["document_id"], "manifest document_id", max_chars=512)
    location = document["location"]
    if not isinstance(location, Mapping) or set(location) != {"logical_path", "line"}:
        raise ValueError("manifest document location is invalid")
    _require_logical_path(location["logical_path"], "manifest document logical_path")
    _require_nonnegative_int(location["line"], "manifest document line", positive=True)
    _provenance(document["provenance"], source="manifest document")
    license_name = _require_metadata_text(document["license"], "manifest license")
    if license_name.casefold() in _DISALLOWED_LICENSE_LABELS:
        raise ValueError("manifest license is not an actionable license label")
    for field in ("language", "domain", "split"):
        _require_label(document[field], f"manifest {field}")
    for field in ("content_sha256", "normalized_sha256"):
        if not is_sha256_fingerprint(document[field]):
            raise ValueError(f"manifest document {field} is invalid")
    for field in ("content_bytes", "normalized_bytes", "normalized_characters"):
        _require_nonnegative_int(document[field], f"manifest document {field}", positive=True)
    token_count = document["token_count"]
    if token_count is not None:
        _require_nonnegative_int(token_count, "manifest document token_count", positive=True)


def validate_training_manifest(payload, *, require_eligible=False):
    if not isinstance(payload, Mapping) or payload.get("schema") != TRAINING_MANIFEST_SCHEMA:
        raise ValueError(f"training manifest must use schema {TRAINING_MANIFEST_SCHEMA}")
    required = set(TRAINING_MANIFEST_JSON_SCHEMA["required"])
    missing = sorted(required - set(payload))
    extra = sorted(set(payload) - set(TRAINING_MANIFEST_JSON_SCHEMA["properties"]))
    if missing or extra:
        raise ValueError(f"training manifest fields mismatch: missing={missing}, extra={extra}")
    expected_schema_fingerprint = canonical_json_sha256(
        TRAINING_MANIFEST_JSON_SCHEMA,
        ensure_ascii=False,
    )
    if payload["schema_fingerprint"] != expected_schema_fingerprint:
        raise ValueError("training manifest schema_fingerprint mismatch")
    expected_fingerprint = _fingerprint_without(payload, "manifest_fingerprint")
    if payload.get("manifest_fingerprint") != expected_fingerprint:
        raise ValueError("training manifest fingerprint mismatch")

    status = payload.get("status")
    allowed = payload.get("formal_training_allowed")
    issues = payload.get("blocking_issues")
    if not isinstance(issues, list):
        raise ValueError("training manifest blocking_issues must be a list")
    for issue in issues:
        if not isinstance(issue, Mapping):
            raise ValueError("training manifest blocking issues must be objects")
        _require_label(issue.get("code"), "blocking issue code")
        _require_metadata_text(issue.get("detail"), "blocking issue detail", max_chars=2048)
    if status not in {"eligible", "blocked"} or not isinstance(allowed, bool):
        raise ValueError("training manifest has invalid status")
    expected_status = "blocked" if issues else "eligible"
    if status != expected_status or allowed != (not issues):
        raise ValueError("training manifest status/issue contract is inconsistent")

    tokenizer_fingerprint = payload.get("tokenizer_fingerprint")
    if tokenizer_fingerprint is not None and not is_sha256_fingerprint(tokenizer_fingerprint):
        raise ValueError("training manifest tokenizer_fingerprint is invalid")
    training_splits = payload.get("training_splits")
    if not isinstance(training_splits, list) or not training_splits:
        raise ValueError("training manifest training_splits must be a non-empty list")
    for split in training_splits:
        _require_label(split, "training split")
    if len(training_splits) != len(set(training_splits)):
        raise ValueError("training manifest training_splits contain duplicates")
    licenses = payload.get("allowed_licenses")
    if not isinstance(licenses, list):
        raise ValueError("training manifest allowed_licenses must be a list")
    for license_name in licenses:
        _require_metadata_text(license_name, "allowed license")
    normalized_licenses = [license_name.casefold() for license_name in licenses]
    if len(normalized_licenses) != len(set(normalized_licenses)):
        raise ValueError("training manifest allowed_licenses contain duplicates")
    required_languages = payload.get("required_languages")
    required_domains = payload.get("required_domains")
    for field_name, values in (
        ("required_languages", required_languages),
        ("required_domains", required_domains),
    ):
        if not isinstance(values, list):
            raise ValueError(f"training manifest {field_name} must be a list")
        for value in values:
            _require_label(value, f"training manifest {field_name}")
        if len(values) != len(set(values)):
            raise ValueError(f"training manifest {field_name} contains duplicates")
    min_training_documents = payload.get("min_training_documents")
    min_training_tokens = payload.get("min_training_tokens")
    _require_nonnegative_int(
        min_training_documents,
        "training manifest min_training_documents",
    )
    _require_nonnegative_int(
        min_training_tokens,
        "training manifest min_training_tokens",
    )

    source_snapshots = payload.get("source_snapshots")
    benchmark_snapshots = payload.get("benchmark_snapshots")
    documents = payload.get("documents")
    if not isinstance(source_snapshots, list) or not isinstance(benchmark_snapshots, list):
        raise ValueError("training manifest snapshots must be lists")
    if not isinstance(documents, list):
        raise ValueError("training manifest documents must be a list")
    for snapshot in source_snapshots:
        _validate_snapshot(snapshot)
    for snapshot in benchmark_snapshots:
        _validate_snapshot(snapshot, benchmark=True)
    document_ids = set()
    normalized_hashes = set()
    for document in documents:
        _validate_manifest_document(document)
        document_id = document["document_id"]
        normalized_hash = document["normalized_sha256"]
        if document_id in document_ids or normalized_hash in normalized_hashes:
            raise ValueError("training manifest contains duplicate documents")
        document_ids.add(document_id)
        normalized_hashes.add(normalized_hash)
        if document["split"] not in set(training_splits):
            raise ValueError("training manifest includes a non-training split")

    expected_mix = realized_mix(documents)
    if payload.get("realized_mix") != expected_mix:
        raise ValueError("training manifest realized_mix mismatch")
    corpus_identity = {
        "schema": "nanochat.cataloged_corpus_identity.v1",
        "sources": source_snapshots,
        "documents": documents,
    }
    expected_corpus_fingerprint = canonical_json_sha256(corpus_identity, ensure_ascii=False)
    if payload.get("corpus_fingerprint") != expected_corpus_fingerprint:
        raise ValueError("training manifest corpus_fingerprint mismatch")

    if allowed:
        if not source_snapshots or not documents:
            raise ValueError("eligible training manifest must contain sources and documents")
        if tokenizer_fingerprint is None or any(
            document["token_count"] is None for document in documents
        ):
            raise ValueError("eligible training manifest requires authenticated token counts")
        if not benchmark_snapshots:
            raise ValueError("eligible training manifest requires benchmark snapshots")
        if not licenses:
            raise ValueError("eligible training manifest requires an explicit license allowlist")
        if not required_languages or not required_domains:
            raise ValueError(
                "eligible training manifest requires explicit language and domain coverage"
            )
        license_set = set(normalized_licenses)
        if any(document["license"].casefold() not in license_set for document in documents):
            raise ValueError("eligible training manifest contains a non-allowlisted license")
        realized_languages = {document["language"] for document in documents}
        if not set(required_languages).issubset(realized_languages):
            raise ValueError("eligible training manifest is missing a required language")
        realized_domains = {document["domain"] for document in documents}
        if not set(required_domains).issubset(realized_domains):
            raise ValueError("eligible training manifest is missing a required domain")
        if len(documents) < min_training_documents:
            raise ValueError("eligible training manifest is below min_training_documents")
        realized_tokens = expected_mix["overall"]["tokens"]
        if realized_tokens is None or realized_tokens < min_training_tokens:
            raise ValueError("eligible training manifest is below min_training_tokens")
    if require_eligible and not allowed:
        codes = [str(issue.get("code")) for issue in issues]
        raise ValueError("training manifest is blocked: " + ", ".join(codes))
    return expected_fingerprint


def validate_data_catalog(payload, *, require_frozen=False, require_training_eligible=False):
    if not isinstance(payload, Mapping) or payload.get("schema") != DATA_CATALOG_SCHEMA:
        raise ValueError(f"data catalog must use schema {DATA_CATALOG_SCHEMA}")
    required = set(DATA_CATALOG_JSON_SCHEMA["required"])
    missing = sorted(required - set(payload))
    allowed_fields = set(DATA_CATALOG_JSON_SCHEMA["properties"])
    extra = sorted(set(payload) - allowed_fields)
    if missing or extra:
        raise ValueError(f"data catalog fields mismatch: missing={missing}, extra={extra}")
    expected_schema_fingerprint = canonical_json_sha256(
        DATA_CATALOG_JSON_SCHEMA,
        ensure_ascii=False,
    )
    if payload["schema_fingerprint"] != expected_schema_fingerprint:
        raise ValueError("data catalog schema_fingerprint mismatch")
    expected_fingerprint = _fingerprint_without(payload, "catalog_fingerprint")
    if payload.get("catalog_fingerprint") != expected_fingerprint:
        raise ValueError("data catalog fingerprint mismatch")
    frozen = payload.get("frozen")
    if not isinstance(frozen, bool) or payload.get("mode") != ("frozen" if frozen else "diagnostic"):
        raise ValueError("data catalog mode/frozen contract is inconsistent")
    if require_frozen and not frozen:
        raise ValueError("a frozen data catalog is required")

    contracts = payload.get("contracts")
    if not isinstance(contracts, Mapping) or set(contracts) != {
        "exact_deduplication",
        "near_duplicate_signature",
        "field_mapping",
        "benchmark_contamination",
        "training_admission_policy",
    }:
        raise ValueError("data catalog contracts must be an object")
    near_contract = contracts.get("near_duplicate_signature")
    expected_near_contract_fields = {
        "algorithm",
        "ngram_size",
        "candidate_hamming_threshold",
        "confirmation_algorithm",
        "confirmation_shingle_size",
        "confirmation_jaccard_threshold",
        "claim",
        "automatic_removal",
    }
    if not isinstance(near_contract, Mapping) or set(near_contract) != (
        expected_near_contract_fields
    ):
        raise ValueError("data catalog near-duplicate contract is invalid")
    near_ngram_size = near_contract.get("ngram_size")
    near_hamming_threshold = near_contract.get("candidate_hamming_threshold")
    near_shingle_size = near_contract.get("confirmation_shingle_size")
    near_jaccard_threshold = near_contract.get("confirmation_jaccard_threshold")
    confirmation_algorithm = near_contract.get("confirmation_algorithm")
    if (
        near_contract.get("algorithm") != LEXICAL_SIMHASH_ALGORITHM
        or isinstance(near_ngram_size, bool)
        or not isinstance(near_ngram_size, int)
        or near_ngram_size < 1
        or isinstance(near_hamming_threshold, bool)
        or not isinstance(near_hamming_threshold, int)
        or not 0 <= near_hamming_threshold <= 64
        or confirmation_algorithm not in (
            LEXICAL_SHINGLE_JACCARD_ALGORITHM, HAN_SHINGLE_JACCARD_ALGORITHM,
        )
        or isinstance(near_shingle_size, bool)
        or not isinstance(near_shingle_size, int)
        or near_shingle_size < 1
        or isinstance(near_jaccard_threshold, bool)
        or not isinstance(near_jaccard_threshold, (int, float))
        or not 0.0 < float(near_jaccard_threshold) <= 1.0
        or near_contract.get("claim") != LEXICAL_ONLY_CLAIM
        or near_contract.get("automatic_removal") is not False
    ):
        raise ValueError("data catalog near-duplicate contract is invalid")
    if contracts.get("exact_deduplication") != "first_seen_normalized_sha256_v1":
        raise ValueError("data catalog exact-deduplication contract is invalid")
    field_mapping = contracts.get("field_mapping")
    expected_field_names = {
        "text",
        "document_id",
        "provenance",
        "license",
        "language",
        "domain",
        "split",
    }
    if not isinstance(field_mapping, Mapping) or set(field_mapping) != expected_field_names:
        raise ValueError("data catalog field-mapping contract is invalid")
    CatalogFields(**dict(field_mapping))
    contamination_contract = contracts.get("benchmark_contamination")
    if not isinstance(contamination_contract, Mapping) or set(contamination_contract) != {
        "exact",
        "benchmark_text_field",
        "ngram_algorithm",
        "ngram_size",
        "minimum_overlap",
        "benchmark_containment_threshold",
        "claim",
    }:
        raise ValueError("data catalog benchmark-contamination contract is invalid")
    if (
        contamination_contract.get("exact") != ["raw_sha256", "normalized_sha256"]
        or not isinstance(contamination_contract.get("benchmark_text_field"), str)
        or not contamination_contract["benchmark_text_field"]
        or any(
            not part
            for part in contamination_contract["benchmark_text_field"].split(".")
        )
        or contamination_contract.get("ngram_algorithm") != CONTAMINATION_NGRAM_ALGORITHM
        or not isinstance(contamination_contract.get("ngram_size"), int)
        or isinstance(contamination_contract.get("ngram_size"), bool)
        or int(contamination_contract["ngram_size"]) < 1
        or not isinstance(contamination_contract.get("minimum_overlap"), int)
        or isinstance(contamination_contract.get("minimum_overlap"), bool)
        or int(contamination_contract["minimum_overlap"]) < 1
        or isinstance(contamination_contract.get("benchmark_containment_threshold"), bool)
        or not isinstance(
            contamination_contract.get("benchmark_containment_threshold"),
            (int, float),
        )
        or not 0.0
        < float(contamination_contract["benchmark_containment_threshold"])
        <= 1.0
        or contamination_contract.get("claim")
        != "lexical_contamination_screen_not_semantic_overlap_proof"
    ):
        raise ValueError("data catalog benchmark-contamination contract is invalid")

    sources = payload.get("sources")
    benchmarks = payload.get("benchmarks")
    documents = payload.get("documents")
    rejected = payload.get("rejected_documents")
    if not all(isinstance(value, list) for value in (sources, benchmarks, documents, rejected)):
        raise ValueError("data catalog source/document fields must be lists")
    for snapshot in sources:
        _validate_snapshot(snapshot)
    for snapshot in benchmarks:
        _validate_snapshot(snapshot, benchmark=True)

    admitted = []
    duplicate_counts = Counter()
    seen_document_ids = set()
    first_by_normalized_hash = {}
    expected_document_fields = set(_TRAINING_DOCUMENT_FIELDS) | {
        "near_duplicate_signatures",
        "contamination_matches",
        "admission",
    }
    for document in documents:
        if not isinstance(document, Mapping) or (set(document) - {"metadata"}) != expected_document_fields:
            raise ValueError("catalog document fields mismatch")
        _validate_manifest_document(_training_document(document))
        document_id = document["document_id"]
        if document_id in seen_document_ids:
            raise ValueError("catalog document ids must be unique")
        seen_document_ids.add(document_id)
        signature_contract = document["near_duplicate_signatures"]
        if not isinstance(signature_contract, Mapping) or set(signature_contract) != {
            LEXICAL_SIMHASH_ALGORITHM
        }:
            raise ValueError("catalog document near-duplicate signatures are invalid")
        signature = signature_contract.get(LEXICAL_SIMHASH_ALGORITHM)
        if not isinstance(signature, Mapping):
            raise ValueError("catalog document lexical SimHash is missing")
        value = signature.get("value")
        if (
            not isinstance(value, str)
            or _SIMHASH_RE.fullmatch(value) is None
            or signature.get("ngram_size") != near_contract["ngram_size"]
            or signature.get("claim") != LEXICAL_ONLY_CLAIM
            or set(signature) != {"value", "ngram_size", "claim"}
        ):
            raise ValueError("catalog document lexical SimHash is invalid")
        matches = document["contamination_matches"]
        if not isinstance(matches, list) or any(not isinstance(match, Mapping) for match in matches):
            raise ValueError("catalog document contamination matches are invalid")
        seen_contamination_matches = set()
        for match in matches:
            match_type = match.get("match_type")
            common_fields = {
                "benchmark",
                "benchmark_id",
                "benchmark_normalized_sha256",
                "match_type",
                "overlap_ngrams",
            }
            expected_fields = (
                common_fields
                if match_type in {"raw_exact", "normalized_exact"}
                else common_fields | {"benchmark_containment", "jaccard"}
            )
            if set(match) != expected_fields or match_type not in {
                "raw_exact",
                "normalized_exact",
                "character_ngram_containment",
            }:
                raise ValueError("catalog document contamination match is invalid")
            _require_label(match.get("benchmark"), "contamination benchmark")
            _require_metadata_text(
                match.get("benchmark_id"),
                "contamination benchmark id",
                max_chars=512,
            )
            if not is_sha256_fingerprint(match.get("benchmark_normalized_sha256")):
                raise ValueError("catalog contamination benchmark fingerprint is invalid")
            match_identity = (match["benchmark"], match["benchmark_id"])
            if match_identity in seen_contamination_matches:
                raise ValueError("catalog document contamination matches contain duplicates")
            seen_contamination_matches.add(match_identity)
            if match_type in {"raw_exact", "normalized_exact"}:
                if match.get("overlap_ngrams") is not None:
                    raise ValueError("catalog exact contamination match overlap must be null")
            else:
                overlap = match.get("overlap_ngrams")
                containment = match.get("benchmark_containment")
                jaccard = match.get("jaccard")
                if (
                    isinstance(overlap, bool)
                    or not isinstance(overlap, int)
                    or overlap < int(contamination_contract["minimum_overlap"])
                    or isinstance(containment, bool)
                    or not isinstance(containment, (int, float))
                    or not float(contamination_contract["benchmark_containment_threshold"])
                    <= float(containment)
                    <= 1.0
                    or isinstance(jaccard, bool)
                    or not isinstance(jaccard, (int, float))
                    or not 0.0 <= float(jaccard) <= 1.0
                ):
                    raise ValueError("catalog n-gram contamination match is invalid")
        admission = document["admission"]
        if not isinstance(admission, Mapping):
            raise ValueError("catalog document admission is invalid")
        normalized_hash = document["normalized_sha256"]
        canonical = first_by_normalized_hash.get(normalized_hash)
        if admission.get("status") == "admitted":
            if set(admission) != {"status"} or canonical is not None:
                raise ValueError("catalog admitted-document dedup contract is inconsistent")
            first_by_normalized_hash[normalized_hash] = document
            admitted.append(document)
        elif admission.get("status") == "duplicate_removed":
            if canonical is None:
                raise ValueError("catalog duplicate appears before its canonical document")
            duplicate_kind = admission.get("kind")
            expected_kind = (
                "raw_exact"
                if document["content_sha256"] == canonical["content_sha256"]
                else "normalized_exact"
            )
            if (
                set(admission)
                != {"status", "kind", "canonical_document_id"}
                or duplicate_kind != expected_kind
                or admission.get("canonical_document_id") != canonical["document_id"]
                or matches
            ):
                raise ValueError("catalog duplicate admission contract is inconsistent")
            duplicate_counts[duplicate_kind] += 1
        else:
            raise ValueError("catalog document has an unknown admission status")

    expected_deduplication = {
        "input_valid_documents": len(documents),
        "admitted_documents": len(admitted),
        "duplicates_removed": sum(duplicate_counts.values()),
        "by_kind": dict(sorted(duplicate_counts.items())),
    }
    if payload.get("deduplication") != expected_deduplication:
        raise ValueError("data catalog deduplication summary mismatch")

    near_duplicates = payload.get("near_duplicates")
    expected_near_summary_fields = {
        "candidate_algorithm",
        "candidate_hamming_threshold",
        "confirmation_algorithm",
        "confirmation_shingle_size",
        "confirmation_jaccard_threshold",
        "cross_split_confirmed_count",
        "cross_split_confirmed",
    }
    if not isinstance(near_duplicates, Mapping) or set(near_duplicates) != (
        expected_near_summary_fields
    ):
        raise ValueError("data catalog near-duplicate summary is invalid")
    if (
        near_duplicates.get("candidate_algorithm") != LEXICAL_SIMHASH_ALGORITHM
        or isinstance(near_duplicates.get("candidate_hamming_threshold"), bool)
        or not isinstance(near_duplicates.get("candidate_hamming_threshold"), int)
        or near_duplicates.get("candidate_hamming_threshold")
        != near_hamming_threshold
        or near_duplicates.get("confirmation_algorithm")
        != confirmation_algorithm
        or isinstance(near_duplicates.get("confirmation_shingle_size"), bool)
        or not isinstance(near_duplicates.get("confirmation_shingle_size"), int)
        or near_duplicates.get("confirmation_shingle_size") != near_shingle_size
        or isinstance(near_duplicates.get("confirmation_jaccard_threshold"), bool)
        or not isinstance(
            near_duplicates.get("confirmation_jaccard_threshold"),
            (int, float),
        )
        or near_duplicates.get("confirmation_jaccard_threshold")
        != float(near_jaccard_threshold)
    ):
        raise ValueError("data catalog near-duplicate summary/contract mismatch")
    confirmed = near_duplicates.get("cross_split_confirmed")
    confirmed_count = near_duplicates.get("cross_split_confirmed_count")
    if not isinstance(confirmed, list):
        raise ValueError("data catalog cross-split near-duplicate findings must be a list")
    if (
        isinstance(confirmed_count, bool)
        or not isinstance(confirmed_count, int)
        or confirmed_count != len(confirmed)
    ):
        raise ValueError("data catalog cross-split near-duplicate count is invalid")
    admitted_by_id = {document["document_id"]: document for document in admitted}
    expected_finding_fields = {
        "left_document_id",
        "left_split",
        "left_normalized_sha256",
        "right_document_id",
        "right_split",
        "right_normalized_sha256",
        "simhash_hamming",
    }
    finding_pairs = set()
    for finding in confirmed:
        if not isinstance(finding, Mapping):
            raise ValueError("data catalog cross-split near-duplicate finding is invalid")
        han_metric = "han_char_shingle_jaccard" in finding
        metric = "han_char_shingle_jaccard" if han_metric else "word_shingle_jaccard"
        if set(finding) != expected_finding_fields | {metric} or (
            han_metric and confirmation_algorithm != HAN_SHINGLE_JACCARD_ALGORITHM
        ):
            raise ValueError("data catalog cross-split near-duplicate finding is invalid")
        left_id = finding.get("left_document_id")
        right_id = finding.get("right_document_id")
        if left_id == right_id or left_id not in admitted_by_id or right_id not in admitted_by_id:
            raise ValueError("cross-split near-duplicate finding references unknown documents")
        pair = tuple(sorted((left_id, right_id)))
        if pair in finding_pairs:
            raise ValueError("cross-split near-duplicate findings contain duplicate pairs")
        finding_pairs.add(pair)
        left = admitted_by_id[left_id]
        right = admitted_by_id[right_id]
        left_signature = int(
            left["near_duplicate_signatures"][LEXICAL_SIMHASH_ALGORITHM]["value"],
            16,
        )
        right_signature = int(
            right["near_duplicate_signatures"][LEXICAL_SIMHASH_ALGORITHM]["value"],
            16,
        )
        hamming = finding.get("simhash_hamming")
        jaccard = finding[metric]
        if (
            finding.get("left_split") != left["split"]
            or finding.get("right_split") != right["split"]
            or left["split"] == right["split"]
            or finding.get("left_normalized_sha256") != left["normalized_sha256"]
            or finding.get("right_normalized_sha256") != right["normalized_sha256"]
            or isinstance(hamming, bool)
            or not isinstance(hamming, int)
            or hamming != (left_signature ^ right_signature).bit_count()
            or (not han_metric and hamming > near_hamming_threshold)
            or isinstance(jaccard, bool)
            or not isinstance(jaccard, (int, float))
            or not float(near_jaccard_threshold) <= float(jaccard) <= 1.0
        ):
            raise ValueError("data catalog cross-split near-duplicate finding is inconsistent")

    manifest = payload.get("training_manifest")
    validate_training_manifest(manifest, require_eligible=require_training_eligible)
    near_issue_findings = []
    for issue in manifest["blocking_issues"]:
        if issue.get("code") != "cross_split_near_duplicate":
            continue
        metric = (
            "han_char_shingle_jaccard" if "han_char_shingle_jaccard" in issue
            else "word_shingle_jaccard"
        )
        finding_fields = expected_finding_fields | {metric}
        expected_issue_fields = finding_fields | {"code", "detail"}
        if (
            set(issue) != expected_issue_fields
            or issue.get("detail")
            != "lexically near-identical content occurs in different splits"
        ):
            raise ValueError("cross-split near-duplicate blocking issue is invalid")
        near_issue_findings.append(
            {key: issue[key] for key in finding_fields}
        )
    if near_issue_findings != confirmed:
        raise ValueError("cross-split near-duplicate findings/blocking issues mismatch")
    expected_policy_contract = {
        "training_splits": manifest["training_splits"],
        "allowed_licenses": manifest["allowed_licenses"],
        "required_languages": manifest["required_languages"],
        "required_domains": manifest["required_domains"],
        "min_training_documents": manifest["min_training_documents"],
        "min_training_tokens": manifest["min_training_tokens"],
    }
    if contracts.get("training_admission_policy") != expected_policy_contract:
        raise ValueError("data catalog training-admission policy mismatch")
    if manifest["source_snapshots"] != sources or manifest["benchmark_snapshots"] != benchmarks:
        raise ValueError("data catalog snapshots do not match the training manifest")
    training_splits = set(manifest["training_splits"])
    training_documents = [document for document in admitted if document["split"] in training_splits]
    if manifest["documents"] != [_training_document(document) for document in training_documents]:
        raise ValueError("data catalog documents do not match the training manifest")
    expected_realized_mix = {
        "admitted": realized_mix(admitted),
        "training": realized_mix(training_documents),
    }
    if payload.get("realized_mix") != expected_realized_mix:
        raise ValueError("data catalog realized_mix mismatch")
    contamination = payload.get("contamination")
    if not isinstance(contamination, Mapping) or set(contamination) != {
        "benchmark_records",
        "rejected_benchmark_records",
        "matched_admitted_documents",
        "matched_training_documents",
    }:
        raise ValueError("data catalog contamination summary is invalid")
    rejected_benchmark_records = contamination.get("rejected_benchmark_records")
    if not isinstance(rejected_benchmark_records, list) or any(
        not isinstance(record, Mapping) for record in rejected_benchmark_records
    ):
        raise ValueError("data catalog rejected benchmark records are invalid")
    benchmark_records = contamination.get("benchmark_records")
    expected_benchmark_records = sum(int(snapshot["lines"]) for snapshot in benchmarks) - len(
        rejected_benchmark_records
    )
    if (
        isinstance(benchmark_records, bool)
        or not isinstance(benchmark_records, int)
        or benchmark_records < 0
        or benchmark_records != expected_benchmark_records
    ):
        raise ValueError("data catalog benchmark-record count is invalid")
    expected_matched_admitted = sum(bool(document["contamination_matches"]) for document in admitted)
    expected_matched_training = sum(
        bool(document["contamination_matches"]) for document in training_documents
    )
    if (
        contamination.get("matched_admitted_documents") != expected_matched_admitted
        or contamination.get("matched_training_documents") != expected_matched_training
    ):
        raise ValueError("data catalog contamination summary mismatch")
    if manifest["formal_training_allowed"]:
        if confirmed:
            raise ValueError("eligible data catalog cannot contain cross-split near duplicates")
        if rejected:
            raise ValueError("eligible data catalog cannot contain rejected documents")
        if rejected_benchmark_records:
            raise ValueError("eligible data catalog cannot contain rejected benchmark records")
        if expected_matched_training:
            raise ValueError("eligible data catalog cannot contain benchmark contamination")
        if any(int(snapshot["lines"]) < 1 for snapshot in benchmarks):
            raise ValueError("eligible data catalog cannot contain an empty benchmark snapshot")
        for document in documents:
            admission = document["admission"]
            if admission["status"] != "duplicate_removed":
                continue
            canonical = first_by_normalized_hash[document["normalized_sha256"]]
            if document["split"] != canonical["split"]:
                raise ValueError("eligible data catalog cannot contain cross-split duplicates")
            if any(
                document[field] != canonical[field]
                for field in ("license", "language", "domain")
            ):
                raise ValueError("eligible data catalog cannot contain duplicate metadata conflicts")
    return expected_fingerprint


def _verified_data_root(root: str | Path) -> Path:
    lexical_root = _lexical_absolute(root)
    _reject_symlink_components(lexical_root, label="data root")
    resolved_root = lexical_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"data root must be a directory: {resolved_root}")
    return resolved_root


def _snapshot_physical_path(root: Path, logical_path: str) -> Path:
    logical_path = _require_logical_path(logical_path, "snapshot logical_path")
    lexical_path = root.joinpath(*logical_path.split("/"))
    _reject_symlink_components(lexical_path, label="snapshot path")
    resolved_path = lexical_path.resolve(strict=True)
    try:
        resolved_path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"snapshot path escapes the data root: {logical_path}") from exc
    return resolved_path


def verify_snapshot_bytes(
    root: str | Path,
    source_snapshots: Sequence[Mapping[str, object]],
    benchmark_snapshots: Sequence[Mapping[str, object]] = (),
):
    """Re-read cataloged files and fail unless every frozen byte identity matches.

    Logical paths are resolved under ``root`` only.  The root and every path
    component must be non-symlink, and the stable reader detects replacement or
    mutation while hashing.  This verifies byte identity, size, and line count;
    it does not reinterpret source records.
    """
    if isinstance(source_snapshots, (str, bytes)) or not isinstance(
        source_snapshots, Sequence
    ):
        raise TypeError("source_snapshots must be a sequence")
    if isinstance(benchmark_snapshots, (str, bytes)) or not isinstance(
        benchmark_snapshots, Sequence
    ):
        raise TypeError("benchmark_snapshots must be a sequence")
    data_root = _verified_data_root(root)
    sources = [dict(snapshot) for snapshot in source_snapshots]
    benchmarks = [dict(snapshot) for snapshot in benchmark_snapshots]
    for snapshot in sources:
        _validate_snapshot(snapshot)
    for snapshot in benchmarks:
        _validate_snapshot(snapshot, benchmark=True)
    logical_paths = [snapshot["logical_path"] for snapshot in (*sources, *benchmarks)]
    if len(logical_paths) != len(set(logical_paths)):
        raise ValueError("snapshot logical paths must be unique")

    total_bytes = 0
    for snapshot in (*sources, *benchmarks):
        path = _snapshot_physical_path(data_root, snapshot["logical_path"])
        reader = _StableJsonlReader(path, snapshot["logical_path"])
        for _line_number, _raw_line in reader:
            pass
        actual = reader.snapshot
        expected = {
            key: snapshot[key]
            for key in ("logical_path", "sha256", "bytes", "lines")
        }
        if actual != expected:
            raise ValueError(
                "snapshot byte identity mismatch for "
                f"{snapshot['logical_path']}: expected={expected}, actual={actual}"
            )
        total_bytes += int(actual["bytes"])

    snapshot_identity = {
        "schema": "nanochat.data_catalog_snapshot_set.v1",
        "sources": sources,
        "benchmarks": benchmarks,
    }
    receipt = {
        "schema": SNAPSHOT_VERIFICATION_SCHEMA,
        "snapshot_set_fingerprint": canonical_json_sha256(
            snapshot_identity,
            ensure_ascii=False,
        ),
        "sources_verified": len(sources),
        "benchmarks_verified": len(benchmarks),
        "bytes_verified": total_bytes,
    }
    receipt["verification_fingerprint"] = canonical_json_sha256(
        receipt,
        ensure_ascii=False,
    )
    return receipt


def verify_data_catalog_sources(
    payload,
    *,
    root: str | Path,
    require_frozen=True,
    require_training_eligible=True,
):
    """Validate a catalog, then bind it to the current source and benchmark bytes."""
    validate_data_catalog(
        payload,
        require_frozen=require_frozen,
        require_training_eligible=require_training_eligible,
    )
    receipt = verify_snapshot_bytes(
        root,
        payload["sources"],
        payload["benchmarks"],
    )
    manifest = payload["training_manifest"]
    receipt.update(
        {
            "catalog_fingerprint": payload["catalog_fingerprint"],
            "manifest_fingerprint": manifest["manifest_fingerprint"],
            "corpus_fingerprint": manifest["corpus_fingerprint"],
            "tokenizer_fingerprint": manifest["tokenizer_fingerprint"],
        }
    )
    receipt.pop("verification_fingerprint")
    receipt["verification_fingerprint"] = canonical_json_sha256(
        receipt,
        ensure_ascii=False,
    )
    return receipt


def _rebuild_data_catalog_from_authenticated_inputs(
    catalog: Mapping[str, object],
    *,
    source_root: str | Path,
    token_counter: Callable[[str], int] | None,
    tokenizer_fingerprint: str | None,
):
    """Reinterpret authenticated inputs instead of trusting catalog findings.

    The caller owns the tokenizer trust boundary: ``token_counter`` must be
    backed by the tokenizer artifact identified by ``tokenizer_fingerprint``.
    Formal catalogs cannot be replayed from their self-reported token counts.
    """
    manifest = catalog["training_manifest"]
    expected_tokenizer = manifest["tokenizer_fingerprint"]
    if (token_counter is None) != (tokenizer_fingerprint is None):
        raise ValueError(
            "authenticated token_counter and tokenizer_fingerprint must be supplied together"
        )
    if expected_tokenizer is None:
        if token_counter is not None:
            raise ValueError("catalog without token counts cannot be rebuilt with a tokenizer")
    else:
        if token_counter is None:
            raise ValueError(
                "authenticated token_counter and tokenizer_fingerprint are required to rebuild "
                "a tokenized data catalog"
            )
        if tokenizer_fingerprint != expected_tokenizer:
            raise ValueError(
                "authenticated tokenizer fingerprint differs from the data catalog binding"
            )
        if not callable(token_counter):
            raise TypeError("token_counter must be callable")

    data_root = _verified_data_root(source_root)
    sources = [
        CatalogSource(
            path=_snapshot_physical_path(data_root, snapshot["logical_path"]),
            logical_path=snapshot["logical_path"],
        )
        for snapshot in catalog["sources"]
    ]
    benchmarks = [
        BenchmarkSource(
            name=snapshot["name"],
            path=_snapshot_physical_path(data_root, snapshot["logical_path"]),
            logical_path=snapshot["logical_path"],
        )
        for snapshot in catalog["benchmarks"]
    ]
    contracts = catalog["contracts"]
    near = contracts["near_duplicate_signature"]
    contamination = contracts["benchmark_contamination"]
    admission = contracts["training_admission_policy"]
    rebuilt = build_data_catalog(
        sources,
        benchmark_sources=benchmarks,
        fields=CatalogFields(**dict(contracts["field_mapping"])),
        benchmark_text_field=contamination["benchmark_text_field"],
        policy=CatalogPolicy(
            training_splits=tuple(admission["training_splits"]),
            allowed_licenses=tuple(admission["allowed_licenses"]),
            required_languages=tuple(admission["required_languages"]),
            required_domains=tuple(admission["required_domains"]),
            min_training_documents=admission["min_training_documents"],
            min_training_tokens=admission["min_training_tokens"],
            near_duplicate_ngram_size=near["ngram_size"],
            near_duplicate_simhash_hamming=near["candidate_hamming_threshold"],
            near_duplicate_shingle_size=near["confirmation_shingle_size"],
            near_duplicate_jaccard_threshold=near["confirmation_jaccard_threshold"],
            near_duplicate_confirmation_algorithm=near["confirmation_algorithm"],
            contamination_ngram_size=contamination["ngram_size"],
            contamination_min_overlap=contamination["minimum_overlap"],
            contamination_threshold=contamination["benchmark_containment_threshold"],
        ),
        token_counter=token_counter,
        tokenizer_fingerprint=tokenizer_fingerprint,
        frozen=bool(catalog["frozen"]),
    )
    if rebuilt != catalog:
        mismatched = sorted(
            key for key in set(rebuilt) | set(catalog) if rebuilt.get(key) != catalog.get(key)
        )
        raise ValueError(
            "data catalog authenticated-source rebuild mismatch; differing top-level fields: "
            + ", ".join(mismatched)
        )
    return rebuilt


def load_verified_data_catalog_snapshot(
    path: str | Path,
    *,
    source_root: str | Path,
    token_counter: Callable[[str], int] | None = None,
    tokenizer_fingerprint: str | None = None,
    require_frozen=True,
    require_training_eligible=True,
):
    """Load, authenticate, and fully rebuild one catalog from referenced bytes."""
    raw_catalog = _stable_read_bytes(path, label="data catalog")
    payload = strict_json_loads(raw_catalog, source=str(path))
    if not isinstance(payload, Mapping):
        raise ValueError("data catalog JSON must be an object")
    catalog = dict(payload)
    receipt = verify_data_catalog_sources(
        catalog,
        root=source_root,
        require_frozen=require_frozen,
        require_training_eligible=require_training_eligible,
    )
    _rebuild_data_catalog_from_authenticated_inputs(
        catalog,
        source_root=source_root,
        token_counter=token_counter,
        tokenizer_fingerprint=tokenizer_fingerprint,
    )
    file_identity = {
        "schema": "nanochat.data_catalog_file_identity.v1",
        "sha256": _sha256_bytes(raw_catalog),
        "bytes": len(raw_catalog),
    }
    return catalog, file_identity, receipt


def governance_catalog_binding(file_identity, verification):
    """Return the exact catalog evidence embedded into converted Parquet manifests."""
    if not isinstance(file_identity, Mapping) or set(file_identity) != {
        "schema",
        "sha256",
        "bytes",
    }:
        raise ValueError("data catalog file identity is invalid")
    if file_identity.get("schema") != "nanochat.data_catalog_file_identity.v1":
        raise ValueError("data catalog file identity schema is invalid")
    if not is_sha256_fingerprint(file_identity.get("sha256")):
        raise ValueError("data catalog file identity fingerprint is invalid")
    _require_nonnegative_int(file_identity.get("bytes"), "data catalog file bytes", positive=True)

    expected_verification_fields = {
        "schema",
        "snapshot_set_fingerprint",
        "sources_verified",
        "benchmarks_verified",
        "bytes_verified",
        "catalog_fingerprint",
        "manifest_fingerprint",
        "corpus_fingerprint",
        "tokenizer_fingerprint",
        "verification_fingerprint",
    }
    if not isinstance(verification, Mapping) or set(verification) != expected_verification_fields:
        raise ValueError("data catalog verification receipt is invalid")
    if verification.get("schema") != SNAPSHOT_VERIFICATION_SCHEMA:
        raise ValueError("data catalog verification receipt schema is invalid")
    for field in (
        "snapshot_set_fingerprint",
        "catalog_fingerprint",
        "manifest_fingerprint",
        "corpus_fingerprint",
        "tokenizer_fingerprint",
        "verification_fingerprint",
    ):
        if not is_sha256_fingerprint(verification.get(field)):
            raise ValueError(f"data catalog verification {field} is invalid")
    expected_verification_fingerprint = canonical_json_sha256(
        {
            key: value
            for key, value in verification.items()
            if key != "verification_fingerprint"
        },
        ensure_ascii=False,
    )
    if verification["verification_fingerprint"] != expected_verification_fingerprint:
        raise ValueError("data catalog verification fingerprint mismatch")
    _require_nonnegative_int(
        verification.get("sources_verified"),
        "data catalog verified source count",
        positive=True,
    )
    _require_nonnegative_int(
        verification.get("benchmarks_verified"),
        "data catalog verified benchmark count",
        positive=True,
    )
    _require_nonnegative_int(
        verification.get("bytes_verified"),
        "data catalog verified bytes",
        positive=True,
    )
    return {
        "schema": GOVERNANCE_CATALOG_BINDING_SCHEMA,
        "file_identity": dict(file_identity),
        "verification": dict(verification),
    }


def catalog_summary(payload):
    """Return a bounded summary suitable for CLI stdout and dry runs."""
    validate_data_catalog(payload)
    manifest = payload["training_manifest"]
    return {
        "schema": payload["schema"],
        "mode": payload["mode"],
        "catalog_fingerprint": payload["catalog_fingerprint"],
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "formal_training_allowed": manifest["formal_training_allowed"],
        "blocking_issue_codes": [issue["code"] for issue in manifest["blocking_issues"]],
        "sources": len(payload["sources"]),
        "benchmarks": len(payload["benchmarks"]),
        "documents": len(payload["documents"]),
        "admitted_documents": payload["deduplication"]["admitted_documents"],
        "duplicates_removed": payload["deduplication"]["duplicates_removed"],
        "cross_split_near_duplicates": payload["near_duplicates"][
            "cross_split_confirmed_count"
        ],
        "rejected_documents": len(payload["rejected_documents"]),
        "matched_training_documents": payload["contamination"][
            "matched_training_documents"
        ],
        "training_mix": payload["realized_mix"]["training"]["overall"],
    }


__all__ = [
    "BenchmarkSource",
    "CatalogFields",
    "CatalogPolicy",
    "CatalogSource",
    "CONTAMINATION_NGRAM_ALGORITHM",
    "DATA_CATALOG_JSON_SCHEMA",
    "DATA_CATALOG_SCHEMA",
    "GOVERNANCE_CATALOG_BINDING_SCHEMA",
    "LEXICAL_ONLY_CLAIM",
    "LEXICAL_SHINGLE_JACCARD_ALGORITHM",
    "LEXICAL_SIMHASH_ALGORITHM",
    "SNAPSHOT_VERIFICATION_SCHEMA",
    "TRAINING_MANIFEST_JSON_SCHEMA",
    "TRAINING_MANIFEST_SCHEMA",
    "build_data_catalog",
    "catalog_summary",
    "governance_catalog_binding",
    "hashed_char_ngrams",
    "lexical_char_ngrams",
    "lexical_simhash64",
    "normalized_word_shingles",
    "load_verified_data_catalog_snapshot",
    "realized_mix",
    "validate_data_catalog",
    "validate_training_manifest",
    "verify_data_catalog_sources",
    "verify_snapshot_bytes",
]
