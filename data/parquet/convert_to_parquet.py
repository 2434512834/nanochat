"""Write local corpora as train, validation, and test Parquet shards."""

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock
from nanochat.disk_preflight import check_free_space

from data.dataset_reader import SUPPORTED_FORMATS, detect_format, iter_records
from data.document_identity import canonical_document_id
from data.session_identity import SESSION_FIELDS, SESSION_VERSION, compact_hash, session_hash
from data.text_fields import text_fields
from data.text_signals import has_visible_text
from data.parquet.quality import (
    NORMALIZATION_VERSION, RULESET_VERSION, evaluate_quality, normalized_hash,
    raw_hash, sample_identity, sha256_file, source_identity, validate_quality_rules, verify_manifest,
    sha256_bytes,
)


SPLITS = ("train", "val", "test")
HOLDOUT_FIRST = ("val", "test", "train")
DEFAULT_SPLIT_RATIOS = {"train": 0.90, "val": 0.05, "test": 0.05}
TEXT_SCHEMA = pa.schema([
    ("text", pa.string()),
    ("source_id", pa.string()),
    ("sample_id", pa.string()),
    ("group_id", pa.string()),
    ("source_file", pa.string()),
    ("source_position", pa.int64()),
    ("domain", pa.string()),
    ("raw_sha256", pa.string()),
    ("normalized_sha256", pa.string()),
])
DIALOGUE_SCHEMA = TEXT_SCHEMA.append(pa.field("turns", pa.list_(pa.string())))


def _session_policy():
    return {
        "version": SESSION_VERSION, "unicode_version": unicodedata.unidata_version,
        "priority": list(HOLDOUT_FIRST), "group_id": "source_or_complete_pairs",
        "group_fields": ["group_id", *SESSION_FIELDS],
        "within_split": ["complete_pairs"],
        "cross_split": ["normalized_text", "complete_pairs", "compact_text", "source_group"],
    }


class DatasetFormatError(ValueError):
    """The files selected for a dataset do not share one format."""


@dataclass
class _DatasetPlan:
    name: str
    path: Path
    options: dict
    files: list[tuple[str | None, Path]]
    seed: int
    boundaries: tuple[int, int] | None
    rows_per_shard: int
    row_group_size: int
    domain: str
    quality_rules: dict
    duplicate_policy: str
    cleaning_fingerprint: str
    session_isolation: bool
    same_split_identity: str


@dataclass
class _FileJob:
    path: Path
    split: str | None
    directory: Path
    options: dict
    seed: int
    boundaries: tuple[int, int] | None
    rows_per_shard: int
    row_group_size: int
    preserve_turns: bool
    source_file: str
    source_id: str
    domain: str
    quality_rules: dict
    session_isolation: bool


def _resolve_path(root, value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Dataset and split paths must be non-empty")
    return (root / Path(value).expanduser()).resolve()


def _directory_sources(path):
    found = False
    for candidate in sorted(path.rglob("*")):
        if candidate.suffix[1:].lower() not in SUPPORTED_FORMATS:
            continue
        if not candidate.is_file() or not candidate.resolve().is_relative_to(path):
            continue
        found = True
        yield candidate
    if not found:
        raise ValueError(f"No supported input files found in {path}")


def _split_source_path(root, value):
    path = _resolve_path(root, value)
    if path.exists():
        return path

    # A bare configured filename can also be found in a subdirectory.
    name = Path(value).name
    if name == str(value):
        matches = [
            candidate for candidate in sorted(root.rglob("*"))
            if candidate.name == name and candidate.is_file()
            and candidate.resolve().is_relative_to(root)
        ]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Multiple files named {value!r} under {root}. Specify a relative path in split_files.")
    raise FileNotFoundError(f"Source path does not exist: {path}")


def _iter_source_files(path, split_files):
    if split_files is None:
        present = {name for name in (*SPLITS, "validation", "valid")
                   if (path / name).is_dir() or (path / name).is_symlink()}
        if present and present != set(SPLITS):
            raise ValueError(f"Incomplete or ambiguous partition directories {sorted(present)} in {path}; "
                             "specify split_files for train, val and test")
        if present:
            split_files = {split: split for split in SPLITS}
    if split_files is None:
        if path.is_file():
            yield None, path
        elif path.is_dir():
            seen = set()
            for candidate in _directory_sources(path):
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    yield None, candidate
        else:
            raise FileNotFoundError(f"Dataset path does not exist: {path}")
        return

    if not isinstance(split_files, Mapping) or set(split_files) != set(SPLITS):
        raise ValueError("split_files must specify train, val, and test")
    if not path.is_dir():
        raise NotADirectoryError(f"split_files requires a dataset directory: {path}")
    seen = set()
    for split in SPLITS:
        values = split_files[split]
        values = values if isinstance(values, list) else [values]
        if not values:
            raise ValueError(f"No source paths specified for {split} in {path}")
        for value in values:
            selected = _split_source_path(path, value)
            if selected.is_dir():
                candidates = _directory_sources(selected)
            elif selected.is_file():
                candidates = (selected,)
            else:
                raise ValueError(f"Expected a dataset file or directory: {selected}")
            for candidate in candidates:
                resolved = candidate.resolve()
                if resolved in seen:
                    raise ValueError(f"Source file is listed more than once: {candidate}")
                seen.add(resolved)
                yield split, candidate


def _validate_source_formats(name, files, declared):
    automatic = declared is None or (isinstance(declared, str) and declared.lower() == "auto")
    expected = None if automatic else detect_format(files[0][1], declared)
    for _, path in files:
        # A declared format can supply the type for explicitly selected files with unknown suffixes.
        actual = detect_format(path) if path.suffix[1:].lower() in SUPPORTED_FORMATS else detect_format(path, declared)
        if expected is not None and actual != expected:
            raise DatasetFormatError(f"{name}数据集下，数据类型不统一")
        expected = actual


def _split_boundaries(ratios):
    if not isinstance(ratios, Mapping) or set(ratios) != set(SPLITS):
        raise ValueError("split_ratios must specify train, val, and test")
    values = [ratios[split] for split in SPLITS]
    if (
        any(type(value) not in (int, float) or not 0 < value < 1 for value in values)
        or not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("split_ratios must be positive numbers that sum to 1")
    space = 1 << 64
    return int(values[0] * space), int(sum(values[:2]) * space)


def _plan_datasets(config, dataset_path):
    if not isinstance(config, Mapping):
        raise ValueError("The dataset configuration must be a mapping")
    datasets = config.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("The configuration must contain at least one dataset")
    root = Path(dataset_path).expanduser().resolve()
    names = set()
    for options in datasets:
        if not isinstance(options, Mapping):
            raise ValueError("Each dataset must be a mapping")
        name = options.get("name")
        if (
            not isinstance(name, str) or not name or name != name.strip() or name.endswith(".")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        ):
            raise ValueError("Each dataset name must be a valid folder name")
        if name.casefold() in names:
            raise ValueError(f"Duplicate dataset name: {name}")
        names.add(name.casefold())

        path = _resolve_path(root, options.get("path"))
        split_files = options.get("split_files")
        files = list(_iter_source_files(path, split_files))
        _validate_source_formats(name, files, options.get("format"))
        ratios = options.get("split_ratios", config.get("split_ratios", DEFAULT_SPLIT_RATIOS))
        boundaries = _split_boundaries(ratios) if files[0][0] is None else None
        seed = options.get("seed", config.get("seed", 42))
        if type(seed) is not int:
            raise ValueError(f"{name}: seed must be an integer")
        rows_per_shard = options.get("rows_per_shard", config.get("rows_per_shard", 65536))
        row_group_size = options.get("row_group_size", config.get("row_group_size", 1024))
        for key, limit in (("rows_per_shard", rows_per_shard), ("row_group_size", row_group_size)):
            if type(limit) is not int or limit < 1:
                raise ValueError(f"{name}: {key} must be a positive integer")
        domain = options.get("domain", "general")
        if not isinstance(domain, str) or not domain or domain != domain.strip():
            raise ValueError(f"{name}: domain must be a non-empty string")
        domain_rules = config.get("domain_quality_rules", {})
        if not isinstance(domain_rules, Mapping):
            raise ValueError("domain_quality_rules must be a mapping")
        # An omitted or null YAML section inherits the domain. Only an
        # explicit mapping (including {}) replaces those thresholds.
        overrides = options.get("quality_rules")
        quality_rules = validate_quality_rules(domain_rules.get(domain) if overrides is None else overrides)
        required = quality_rules.get("required_text_columns")
        if required and (
            "text_columns" not in options or options.get("record_type", "text") != "text"
            or detect_format(files[0][1], options.get("format")) == "txt"
            or not set(required).issubset(text_fields(options))
        ):
            raise ValueError(f"{name}: required_text_columns must select columns from structured text_columns")
        duplicate_policy = options.get("duplicate_policy", config.get("duplicate_policy", "audit"))
        if duplicate_policy not in ("audit", "drop", "error_cross_split"):
            raise ValueError(f"{name}: duplicate_policy must be audit, drop, or error_cross_split")
        same_split_identity = options.get("same_split_identity", config.get("same_split_identity", "normalized"))
        if same_split_identity not in ("normalized", "raw") or (
            same_split_identity == "raw" and duplicate_policy != "drop"
        ):
            raise ValueError(f"{name}: same_split_identity must be normalized or raw with duplicate_policy: drop")
        switches = (config.get("session_isolation", False), options.get("session_isolation", False))
        if not all(isinstance(switch, bool) for switch in switches):
            raise ValueError(f"{name}: session_isolation must be a boolean")
        session_isolation = any(switches)
        if session_isolation and (options.get("record_type") != "dialogue_turns" or duplicate_policy != "drop"):
            raise ValueError(f"{name}: session_isolation requires dialogue_turns and duplicate_policy: drop")
        cleaning_fingerprint = sha256_bytes(json.dumps({
            "normalization_version": NORMALIZATION_VERSION,
            "ruleset_version": RULESET_VERSION,
            "domain": domain,
            "quality_rules": quality_rules,
            "duplicate_policy": duplicate_policy,
            "same_split_identity": same_split_identity,
            **({"session_isolation": _session_policy()} if session_isolation else {}),
        }, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        reader_options = dict(options)
        reader_options.pop("session_isolation", None)
        for key in ("name", "path", "split_files", "split_ratios", "seed", "rows_per_shard", "row_group_size",
                    "domain", "quality_rules", "duplicate_policy", "same_split_identity"):
            reader_options.pop(key, None)
        for field in ("group_field", "document_id_field"):
            value = reader_options.get(field)
            if value is not None and (not isinstance(value, str) or not value.strip()
                                      or value != value.strip()):
                raise ValueError(f"{name}: {field} must be a nonempty source field name")
        if reader_options.get("document_id_field") and (
            session_isolation or (reader_options.get("group_field") and boundaries is not None)
        ):
            raise ValueError(f"{name}: declaring both document and group identity requires explicit splits without session_isolation")
        yield _DatasetPlan(
            name, path, reader_options, files, seed, boundaries, rows_per_shard,
            row_group_size, domain, quality_rules, duplicate_policy, cleaning_fingerprint, session_isolation,
            same_split_identity,
        )


def iter_dataset_sources(config, dataset_path) -> Iterator[tuple[str, str | None, Path, dict]]:
    """Yield the local files selected by the configuration with their reader options."""
    for plan in _plan_datasets(config, dataset_path):
        for split, path in plan.files:
            yield plan.name, split, path, plan.options


def _source_fingerprint_for_plan(plan) -> str:
    entries = sorted((path.relative_to(plan.path).as_posix() if plan.path.is_dir() else path.name,
                      path.stat().st_size, sha256_file(path)) for _, path in plan.files)
    return sha256_bytes(json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _conversion_fingerprint(plan, preserve_turns: bool) -> str:
    # Older readers could accept invisible-only text and ambiguous groups
    # even with byte-identical input and unchanged thresholds.
    settings = {
        "version": 4, "name": plan.name, "options": plan.options,
        "files": [(split, path.relative_to(plan.path).as_posix() if plan.path.is_dir() else path.name)
                  for split, path in plan.files],
        "seed": plan.seed, "boundaries": plan.boundaries,
        "rows_per_shard": plan.rows_per_shard, "row_group_size": plan.row_group_size,
        "cleaning_fingerprint": plan.cleaning_fingerprint,
        "preserve_turns": bool(preserve_turns and plan.options.get("record_type") == "dialogue_turns"),
    }
    return sha256_bytes(json.dumps(settings, sort_keys=True, ensure_ascii=False,
                                   separators=(",", ":"), default=str).encode("utf-8"))


class _ShardWriter:
    """Buffer a row group and keep at most one Parquet shard open."""

    def __init__(self, directory, rows_per_shard, row_group_size, schema):
        self.directory = directory
        self.rows_per_shard = rows_per_shard
        self.row_group_size = row_group_size
        self.files = []
        self.rows = 0
        self._part_rows = 0
        self._schema = schema
        self._pending = {name: [] for name in schema.names}
        self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None and self._pending["text"]:
                self._flush()
        finally:
            self._close_shard()

    def add(self, record, metadata):
        self._pending["text"].append(record.text)
        if "turns" in self._pending:
            self._pending["turns"].append(record.turns)
        for name, value in metadata.items():
            self._pending[name].append(value)
        if len(self._pending["text"]) >= min(self.row_group_size, self.rows_per_shard - self._part_rows):
            self._flush()

    def _flush(self):
        if self._writer is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"part-{len(self.files):05d}.parquet"
            self._writer = pq.ParquetWriter(
                path, self._schema, compression="zstd", compression_level=3,
                use_dictionary=False, write_statistics=False,
            )
            self.files.append(path)
        table = pa.Table.from_pydict(self._pending, schema=self._schema)
        self._writer.write_table(table, row_group_size=self.row_group_size)
        count = table.num_rows
        for column in self._pending.values():
            column.clear()
        self._part_rows += count
        self.rows += count
        if self._part_rows == self.rows_per_shard:
            self._close_shard()

    def _close_shard(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            self._part_rows = 0


def _choose_split(text, seed_key, boundaries):
    digest = hashlib.blake2b(text.encode("utf-8"), key=seed_key, digest_size=8).digest()
    score = int.from_bytes(digest, "big")
    if score < boundaries[0]:
        return "train"
    if score < boundaries[1]:
        return "val"
    return "test"


def _complete_pairs_hash(turns):
    # LCCC SFT excludes an unanswered final user message. BASE still sees all turns.
    return session_hash(list(turns[:-1] if len(turns) % 2 else turns))


def _valid_group_type(value, session_isolation):
    if session_isolation:
        return type(value) in (str, int)
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Decimal):
        return value.is_finite()
    # Stringifying containers would make group identity depend on key order.
    return isinstance(value, (str, bytes)) or not isinstance(value, Collection)


def _convert_file(job):
    source_sha256 = sha256_file(job.path)
    seed_key = hashlib.sha256(str(job.seed).encode("ascii")).digest()
    errors = []
    read = skipped = 0
    rejection_counts = Counter()
    rejection_splits = Counter()
    schema = DIALOGUE_SCHEMA if job.preserve_turns else TEXT_SCHEMA
    document_field = job.options.get("document_id_field")
    if document_field:
        schema = schema.append(pa.field("source_document_id", pa.string(), nullable=False))
    job.directory.mkdir(parents=True, exist_ok=True)
    rejection_path = job.directory / "rejections.jsonl"
    with ExitStack() as stack:
        rejection_stream = stack.enter_context(rejection_path.open("w", encoding="utf-8"))
        writers = {
            split: stack.enter_context(_ShardWriter(
                job.directory / split, job.rows_per_shard, job.row_group_size, schema,
            ))
            for split in ((job.split,) if job.split else SPLITS)
        }
        for record in iter_records(job.path, job.options):
            read += 1
            sample_id = sample_identity(job.source_id, record.position if record.position is not None else read)
            if record.fatal or (job.session_isolation and record.error):
                raise ValueError(f"{job.path}:{record.position or '?'}: {record.error}")
            raw_sha256 = raw_hash(record.raw)
            group_field = job.options.get("group_field")
            if job.session_isolation:
                if not record.turns or len(record.turns) < 2 or not all(map(has_visible_text, record.turns)):
                    raise ValueError(f"{job.path}:{record.position}: invalid session turns")
                if group_field is None and isinstance(record.raw, Mapping):
                    present = [key for key in ("group_id", *SESSION_FIELDS) if key in record.raw]
                    if len(present) > 1:
                        raise ValueError(f"{job.path}:{record.position}: specify group_field for multiple session IDs")
                    group_field = present[0] if present else None
            if group_field is not None:
                raw_group = record.raw.get(group_field) if isinstance(record.raw, Mapping) else None
                if not _valid_group_type(raw_group, job.session_isolation):
                    raise ValueError(f"{job.path}:{record.position}: invalid group_field {group_field!r}")
                if raw_group is None or not has_visible_text(str(raw_group)):
                    if not record.error and record.text:
                        raise ValueError(f"{job.path}:{record.position}: missing group_field {group_field!r}")
                    group_id = None
                else:
                    group_id = normalized_hash(str(raw_group))
            elif job.session_isolation:
                group_id = _complete_pairs_hash(record.turns)
            else:
                group_id = None
            document_id = None
            if document_field and record.text and not record.error:
                value = record.raw.get(document_field) if isinstance(record.raw, Mapping) else None
                try:
                    document_id = canonical_document_id(value, document_field)
                    if not has_visible_text(document_id):
                        raise ValueError(f"Invalid {document_field}")
                except ValueError as error:
                    raise ValueError(f"{job.path}:{record.position}: {error}") from error
            assigned_split = job.split or (
                _choose_split(document_id or group_id or record.text, seed_key, job.boundaries)
                if record.text else None
            )
            reasons = []
            if record.error:
                reasons.append({"rule_id": "reader_error", "detail": record.error})
            elif not record.text:
                reasons.append({"rule_id": "empty_text", "detail": "No training text to export"})
            else:
                reasons.extend(evaluate_quality(record.text, job.quality_rules, raw=record.raw))
            if reasons:
                skipped += 1
                rejection_counts.update(reason["rule_id"] for reason in reasons)
                rejection_splits[assigned_split or "unassigned"] += 1
                rejection_stream.write(json.dumps({
                    "sample_id": sample_id, "source_id": job.source_id, "group_id": group_id,
                    "source_file": job.source_file, "source_position": record.position,
                    "domain": job.domain, "split": assigned_split, "raw_sha256": raw_sha256,
                    "normalized_sha256": normalized_hash(record.text) if record.text else None,
                    "reason_codes": [reason["rule_id"] for reason in reasons],
                    "reasons": reasons,
                }, ensure_ascii=False) + "\n")
                if len(errors) < 10:
                    errors.append({"position": record.position, "error": record.error or ", ".join(reason["rule_id"] for reason in reasons)})
                continue
            split = assigned_split
            writers[split].add(record, {
                **({"source_document_id": document_id} if document_field else {}),
                "source_id": job.source_id, "sample_id": sample_id, "group_id": group_id,
                "source_file": job.source_file, "source_position": record.position,
                "domain": job.domain, "raw_sha256": raw_sha256,
                "normalized_sha256": normalized_hash(record.text),
            })
    if sha256_file(job.path) != source_sha256:
        raise ValueError(f"Source file changed during conversion: {job.path}")
    return {
        "path": str(job.path),
        "split": job.split,
        "rows_read": read,
        "rows_skipped": skipped,
        "source_file": job.source_file,
        "domain": job.domain,
        "source_size_bytes": job.path.stat().st_size,
        "source_sha256": source_sha256,
        "rejection_counts": dict(rejection_counts),
        "rejection_splits": dict(rejection_splits),
        "rejections_path": rejection_path,
        "errors": errors,
        "shards": {split: (writer.rows, writer.files) for split, writer in writers.items()},
    }


def _drop_exact_duplicates(directory, split_info, shard_integrity, connection, row_group_size):
    """Rewrite only shards with duplicate IDs, retaining the original schema."""
    for split in SPLITS:
        info = split_info[split]
        for shard in list(info["shards"]):
            dropped_ids = {
                sample_id for (sample_id,) in connection.execute(
                    "SELECT sample_id FROM drops WHERE shard = ?", (shard,),
                )
            }
            drop_count = len(dropped_ids)
            if not drop_count:
                continue
            path = directory / shard
            temporary = path.with_suffix(".filtered")
            writer = None
            kept = 0
            with pq.ParquetFile(path) as parquet, ExitStack() as shard_output:
                original = parquet.metadata.num_rows
                for batch in parquet.iter_batches(batch_size=row_group_size):
                    rows = [
                        row for row in batch.to_pylist()
                        if row["sample_id"] not in dropped_ids
                    ]
                    if rows:
                        if writer is None:
                            writer = shard_output.enter_context(pq.ParquetWriter(
                                temporary, parquet.schema_arrow, compression="zstd", compression_level=3,
                                use_dictionary=False, write_statistics=False,
                            ))
                        writer.write_table(pa.Table.from_pylist(rows, schema=parquet.schema_arrow),
                                           row_group_size=row_group_size)
                        kept += len(rows)
            if original != kept + drop_count:
                raise ValueError(f"Duplicate filtering row count mismatch for {shard}")
            info["rows"] -= drop_count
            if kept:
                temporary.replace(path)
                shard_integrity[shard] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            else:
                path.unlink()
                info["shards"].remove(shard)
                shard_integrity.pop(shard)


def _raw_training_duplicate(connection, text, turns, row):
    key = raw_hash(["turns", turns] if turns is not None else ["text", text])
    if connection.execute("INSERT OR IGNORE INTO raw_train VALUES (?,?,?)",
                          (key, row["sample_id"], row["raw_sha256"])).rowcount:
        return None
    sample_id, raw_digest = connection.execute(
        "SELECT sample_id, raw_digest FROM raw_train WHERE key=?", (key,),
    ).fetchone()
    return sample_id, "train", raw_digest, "raw_exact_duplicate"


def _session_duplicate(connection, row, split, *, raw_training):
    """Index accepted representatives only. Never include dialogue text in the audit log."""
    text, turns = row.pop("text"), row.pop("turns")
    if (not row["group_id"] or text != "\n".join(turns)
            or normalized_hash(text) != row["normalized_sha256"]):
        raise ValueError(f"Inconsistent session metadata for {row['sample_id']}")
    digest = bytes.fromhex(row["normalized_sha256"])
    complete = bytes.fromhex(_complete_pairs_hash(turns))
    compact = bytes.fromhex(compact_hash(text))
    group = bytes.fromhex(row["group_id"])
    row.update(compact_sha256=compact.hex(), complete_pairs_sha256=complete.hex())

    # Resolve the structured match first: two different conversations can
    # flatten to the same text when a turn itself contains a newline.
    session = connection.execute(
        "SELECT sample_id, split, raw_digest, digest FROM seen WHERE complete = ?", (complete,),
    ).fetchone()

    # Prefer a held-out session, then a held-out text/group conflict, then
    # a repeat in the current split. Never merge by flattened text alone.
    protected = [(b"t" + compact, "compact_text_overlap")]
    if group != complete:
        protected.append((b"g" + group, "source_group_overlap"))
    if split != HOLDOUT_FIRST[0] and (session is None or session[1] == split):
        for key, reason in protected:
            first = connection.execute(
                "SELECT sample_id, split, raw_digest, digest FROM held "
                "JOIN seen USING (complete) WHERE held.key = ? AND split != ?",
                (key, split),
            ).fetchone()
            if first:
                if first[3] == digest:
                    reason = "normalized_exact_duplicate"
                return (*first[:3], reason)
    if session:
        reason = "normalized_exact_duplicate" if session[3] == digest else "complete_session_duplicate"
        return (*session[:3], reason)
    if raw_training:
        return _raw_training_duplicate(connection, text, turns, row)

    connection.execute(
        "INSERT INTO seen VALUES (?, ?, ?, ?, ?)",
        (digest, row["sample_id"], split, row["raw_sha256"], complete),
    )
    if split != "train":
        for key, _ in protected:
            connection.execute("INSERT OR IGNORE INTO held VALUES (?, ?)", (key, complete))
    return None


def _normalized_duplicate(connection, row, split, *, raw_training):
    digest = row["normalized_sha256"]
    text, turns = row.pop("text", None), row.pop("turns", None)
    if raw_training:
        first = connection.execute(
            "SELECT sample_id, split, raw_digest FROM seen WHERE digest=?", (digest,),
        ).fetchone()
        if first:
            return (*first, "normalized_exact_duplicate")
        return _raw_training_duplicate(connection, text, turns, row)
    if connection.execute(
        "INSERT OR IGNORE INTO seen VALUES (?, ?, ?, ?)",
        (digest, row["sample_id"], split, row["raw_sha256"]),
    ).rowcount:
        return None
    first = connection.execute(
        "SELECT sample_id, split, raw_digest FROM seen WHERE digest = ?", (digest,),
    ).fetchone()
    return (*first, "normalized_exact_duplicate")


def _audit_exact_duplicates(directory, split_info, shard_integrity, policy, row_group_size, *,
                            session_isolation, same_split_identity):
    """Audit normalized repeats and optionally exclude all but one sample.

    Drop mode keeps validation before test before training, protecting held-out
    examples when the same document also occurs in training. The disk-backed
    index and bounded Parquet batches avoid loading the corpus into memory.
    """
    index_path = directory / ".exact-duplicate-index.sqlite3"
    duplicates_path = directory / "exact_duplicates.jsonl"
    connection = sqlite3.connect(index_path)
    duplicates = Counter()
    dropped_by_source = defaultdict(Counter)
    dropped_by_source_split = Counter()
    match_counts = Counter()
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        if session_isolation:
            connection.execute("CREATE TABLE seen (digest BLOB, sample_id TEXT, split TEXT, "
                               "raw_digest TEXT, complete BLOB PRIMARY KEY) WITHOUT ROWID")
            connection.execute("CREATE TABLE held (key BLOB PRIMARY KEY, complete BLOB) WITHOUT ROWID")
        else:
            connection.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY, sample_id TEXT, split TEXT, raw_digest TEXT)")
        if same_split_identity == "raw":
            connection.execute("CREATE TABLE raw_train (key TEXT PRIMARY KEY, sample_id TEXT, raw_digest TEXT)")
        connection.execute("CREATE TABLE drops (sample_id TEXT PRIMARY KEY, shard TEXT)")
        connection.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, split TEXT, sample_id TEXT)")
        order = HOLDOUT_FIRST if policy == "drop" else SPLITS
        find_duplicate = _session_duplicate if session_isolation else _normalized_duplicate
        with duplicates_path.open("w", encoding="utf-8") as stream, (directory / "rejections.jsonl").open("a", encoding="utf-8") as rejected, connection:
            for split in order:
                for shard in split_info[split]["shards"]:
                    with pq.ParquetFile(directory / shard) as parquet:
                        fields = ["sample_id", "source_id", "source_file", "source_position", "domain", "raw_sha256", "normalized_sha256"]
                        if "source_document_id" in parquet.schema_arrow.names:
                            fields.append("source_document_id")
                        if session_isolation:
                            fields += ["text", "turns", "group_id"]
                        raw_training = same_split_identity == "raw" and split == "train"
                        if raw_training and not session_isolation:
                            fields.append("text")
                            if "turns" in parquet.schema_arrow.names:
                                fields.append("turns")
                        for batch in parquet.iter_batches(batch_size=4096, columns=fields):
                            for row in batch.to_pylist():
                                if document_id := row.get("source_document_id"):
                                    connection.execute("INSERT OR IGNORE INTO documents VALUES (?, ?, ?)",
                                                       (document_id, split, row["sample_id"]))
                                    first_split, first_sample = connection.execute(
                                        "SELECT split, sample_id FROM documents WHERE id = ?", (document_id,),
                                    ).fetchone()
                                    if first_split != split:
                                        raise ValueError(
                                            f"Document identity crosses splits ({first_split} and {split}): "
                                            f"samples {first_sample} and {row['sample_id']}."
                                        )
                                first = find_duplicate(connection, row, split, raw_training=raw_training)
                                if first is None:
                                    continue
                                first_id, first_split, first_raw, reason = first
                                match_counts[reason] += 1
                                cross_split = first_split != split
                                duplicates["total"] += 1
                                duplicates["cross_split" if cross_split else "within_split"] += 1
                                duplicates[f"split:{split}"] += 1
                                duplicate = {
                                    **row, "split": split, "first_sample_id": first_id,
                                    "first_split": first_split, "cross_split": cross_split,
                                    "raw_exact": row["raw_sha256"] == first_raw,
                                    "dropped": policy == "drop",
                                    **({"match": reason} if session_isolation or raw_training else {}),
                                }
                                stream.write(json.dumps(duplicate, ensure_ascii=False) + "\n")
                                if policy == "drop":
                                    connection.execute("INSERT INTO drops VALUES (?, ?)", (row["sample_id"], shard))
                                    dropped_by_source[row["source_file"]][reason] += 1
                                    dropped_by_source_split[(row["source_file"], split)] += 1
                                    rejected.write(json.dumps({
                                        **row, "split": split, "kept_sample_id": first_id,
                                        "kept_split": first_split,
                                        "reason_codes": [reason],
                                        "reasons": [{"rule_id": reason, "detail": {
                                            "normalized_exact_duplicate": "Repeated normalized SHA256",
                                            "raw_exact_duplicate": "Repeated original training text or turns",
                                        }.get(reason, "Protected session identity")}],
                                    }, ensure_ascii=False) + "\n")
        if policy == "error_cross_split" and duplicates["cross_split"]:
            raise ValueError(f"{duplicates['cross_split']} normalized exact duplicates cross dataset splits")
        if policy == "drop":
            if session_isolation or same_split_identity == "raw":
                total = sum(info["rows"] for info in split_info.values())
                kept = connection.execute("SELECT count(*) FROM seen").fetchone()[0]
                if same_split_identity == "raw":
                    kept += connection.execute("SELECT count(*) FROM raw_train").fetchone()[0]
                removed = connection.execute("SELECT count(*) FROM drops").fetchone()[0]
                if (kept + removed != total or removed != duplicates["total"]
                        or connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]):
                    raise ValueError("Duplicate index failed integrity or row accounting")
            connection.execute("CREATE INDEX drops_by_shard ON drops(shard)")
            _drop_exact_duplicates(directory, split_info, shard_integrity, connection, row_group_size)
    finally:
        connection.close()
        index_path.unlink(missing_ok=True)
    return {
        "policy": policy, "dropped": sum(dropped_by_source_split.values()),
        "total": duplicates["total"], "cross_split": duplicates["cross_split"],
        "within_split": duplicates["within_split"],
        "by_split": {split: duplicates[f"split:{split}"] for split in SPLITS},
        "records_file": duplicates_path.name,
        "same_split_identity": same_split_identity,
        **({"session_isolation": _session_policy(), "by_match": dict(match_counts)} if session_isolation else {}),
    }, dropped_by_source, dropped_by_source_split


def _finalize_dataset(plan, results, directory, *, preserve_turns=False):
    split_info = {split: {"rows": 0, "shards": []} for split in SPLITS}
    shard_integrity = {}
    rejection_counts = Counter()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "rejections.jsonl").open("w", encoding="utf-8") as rejected:
        for result in results:
            rejection_counts.update(result["rejection_counts"])
            with result.pop("rejections_path").open("r", encoding="utf-8") as source:
                for line in source:
                    rejected.write(line)
    for result in results:
        for split, (rows, shards) in result.pop("shards").items():
            info = split_info[split]
            info["rows"] += rows
            for shard in shards:
                relative = Path(split) / f"part-{len(info['shards']):05d}.parquet"
                target = directory / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shard.rename(target)
                info["shards"].append(relative.as_posix())
                shard_integrity[relative.as_posix()] = {
                    "size_bytes": target.stat().st_size, "sha256": sha256_file(target),
                }
    empty_splits = [split for split in SPLITS if split_info[split]["rows"] == 0]
    if empty_splits:
        raise ValueError(
            f"{plan.name}: no usable records in {', '.join(empty_splits)}. "
            "Check the inputs or adjust the split ratios for unsplit data."
        )

    rows_after_quality = sum(info["rows"] for info in split_info.values())
    rows_by_split_after_quality = {split: split_info[split]["rows"] for split in SPLITS}
    duplicate_report, dropped_by_source, dropped_by_source_split = _audit_exact_duplicates(
        directory, split_info, shard_integrity, plan.duplicate_policy, plan.row_group_size,
        session_isolation=plan.session_isolation, same_split_identity=plan.same_split_identity,
    )
    for result in results:
        reasons = dropped_by_source[result["source_file"]]
        dropped = sum(reasons.values())
        result["duplicates_dropped"] = dropped
        result["rows_skipped"] += dropped
        if dropped:
            result["rejection_counts"].update(reasons)
            rejection_counts.update(reasons)
            for split in SPLITS:
                count = dropped_by_source_split[(result["source_file"], split)]
                if count:
                    result["rejection_splits"][split] = result["rejection_splits"].get(split, 0) + count
    empty_splits = [split for split in SPLITS if split_info[split]["rows"] == 0]
    if empty_splits:
        raise ValueError(f"{plan.name}: no usable records in {', '.join(empty_splits)} after exact deduplication")
    rejected_by_split = Counter()
    for result in results:
        rejected_by_split.update(result["rejection_splits"])
    by_split = {
        split: {
            "rows_after_quality_rules": rows_by_split_after_quality[split],
            "rows_accepted": split_info[split]["rows"],
            "rows_rejected": rejected_by_split[split],
        }
        for split in SPLITS
    }
    if rejected_by_split["unassigned"]:
        by_split["unassigned"] = {"rows_accepted": 0, "rows_rejected": rejected_by_split["unassigned"]}
    by_source = {
        result["source_file"]: {
            "rows_read": result["rows_read"],
            "rows_accepted": result["rows_read"] - result["rows_skipped"],
            "rows_rejected": result["rows_skipped"],
            "rejection_counts": result["rejection_counts"],
        }
        for result in results
    }
    quality_report = {
        "domain": plan.domain,
        "quality_rules": plan.quality_rules,
        "duplicate_policy": plan.duplicate_policy,
        "cleaning_fingerprint": plan.cleaning_fingerprint,
        "ruleset_version": RULESET_VERSION,
        "rows_read": sum(result["rows_read"] for result in results),
        "rows_after_quality_rules": rows_after_quality,
        "rows_after_exact_dedup": sum(info["rows"] for info in split_info.values()),
        "rows_accepted": sum(info["rows"] for info in split_info.values()),
        "rows_rejected": sum(result["rows_skipped"] for result in results),
        "by_domain": {plan.domain: {
            "rows_read": sum(result["rows_read"] for result in results),
            "rows_after_quality_rules": rows_after_quality,
            "rows_accepted": sum(info["rows"] for info in split_info.values()),
            "rows_rejected": sum(result["rows_skipped"] for result in results),
        }},
        "by_split": by_split,
        "by_source": by_source,
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "rejections_file": "rejections.jsonl",
        "exact_duplicates": duplicate_report,
    }
    (directory / "quality_report.json").write_text(
        json.dumps(quality_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    audit_integrity = {
        name: {"size_bytes": (directory / name).stat().st_size, "sha256": sha256_file(directory / name)}
        for name in ("rejections.jsonl", "exact_duplicates.jsonl", "quality_report.json")
    }
    source_fingerprint = sha256_bytes(json.dumps(
        sorted(
            (result["source_file"], result["source_size_bytes"], result["source_sha256"])
            for result in results
        ), separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8"))
    manifest = {
        "schema_version": 2,
        "normalization_version": NORMALIZATION_VERSION,
        "cleaning_fingerprint": plan.cleaning_fingerprint,
        "source_fingerprint": source_fingerprint,
        "conversion_fingerprint": _conversion_fingerprint(plan, preserve_turns),
        "duplicate_policy": plan.duplicate_policy,
        "name": plan.name,
        "source": str(plan.path),
        "seed": plan.seed,
        "rows_read": sum(result["rows_read"] for result in results),
        "rows_skipped": sum(result["rows_skipped"] for result in results),
        "splits": split_info,
        "shard_integrity": shard_integrity,
        "audit_integrity": audit_integrity,
        "quality_report": quality_report,
        "files": results,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return manifest


def _check_destinations(plans, output_dir):
    for plan in plans:
        destination = output_dir / plan.name
        if destination.is_symlink() or (
            destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
        ):
            raise FileExistsError(f"Dataset output already exists: {destination}")


def convert_datasets(config, dataset_path, output_dir, workers=1, *, preserve_turns=False,
                     reuse_existing=False) -> list[dict]:
    """Convert selected files and publish one completed directory per dataset."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    plans = list(_plan_datasets(config, dataset_path))
    if any(plan.session_isolation for plan in plans) and not preserve_turns:
        raise ValueError("session_isolation requires --preserve-turns")
    if not preserve_turns and any(plan.same_split_identity == "raw" and
                                  plan.options.get("record_type") == "dialogue_turns" for plan in plans):
        raise ValueError("raw identity for dialogue_turns requires --preserve-turns")
    output = Path(output_dir).expanduser().resolve()
    for plan in plans:
        if plan.path.is_dir() and output.is_relative_to(plan.path):
            raise ValueError(f"Output directory is inside dataset input: {plan.path}")
    destinations = [output / plan.name for plan in plans]
    if reuse_existing and all(destination.is_dir() for destination in destinations):
        manifests = []
        for plan, destination in zip(plans, destinations):
            require_identity = bool(plan.options.get("document_id_field") and plan.options.get("group_field"))
            verify_manifest(destination, reject_cross_split=plan.session_isolation,
                            require_split_identities=require_identity)
            manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            if (manifest.get("source_fingerprint") != _source_fingerprint_for_plan(plan)
                    or manifest.get("conversion_fingerprint") != _conversion_fingerprint(plan, preserve_turns)):
                raise ValueError(f"Existing converted dataset source or settings changed: {destination}")
            if plan.session_isolation and (
                manifest["quality_report"]["exact_duplicates"].get("session_isolation") != _session_policy()
                or manifest["quality_report"]["cleaning_fingerprint"] != plan.cleaning_fingerprint
            ):
                raise ValueError(f"Existing dataset lacks matching session isolation evidence: {destination}")
            if plan.duplicate_policy == "drop":
                # Previous deduplication could publish intact files with an
                # oversized row group. Keep compatible outputs reusable.
                for split in manifest["splits"].values():
                    for shard in split["shards"]:
                        with pq.ParquetFile(destination / shard) as parquet:
                            if any(parquet.metadata.row_group(index).num_rows > plan.row_group_size
                                   for index in range(parquet.num_row_groups)):
                                raise ValueError(
                                    f"Existing converted shard exceeds row_group_size={plan.row_group_size}: "
                                    f"{destination / shard}. Reconvert into a new output directory."
                                )
            manifests.append(manifest)
        return manifests
    # Staging and duplicate filtering can temporarily retain multiple copies.
    # This is an estimate; an actual ENOSPC still fails the staged conversion.
    source_bytes = sum(path.stat().st_size for plan in plans for _, path in plan.files)
    check_free_space(output, source_bytes * 3, label="dataset conversion and temporary shards")
    output.mkdir(parents=True, exist_ok=True)
    _check_destinations(plans, output)

    with TemporaryDirectory(prefix=".convert-", dir=output) as temporary:
        stage = Path(temporary)
        jobs = [
            _FileJob(
                path, split, stage / "jobs" / str(index) / str(file_index), plan.options,
                plan.seed, plan.boundaries, plan.rows_per_shard, plan.row_group_size,
                preserve_turns and plan.options.get("record_type") == "dialogue_turns",
                path.relative_to(plan.path).as_posix() if plan.path.is_dir() else path.name,
                source_identity(
                    plan.name,
                    path.relative_to(plan.path).as_posix() if plan.path.is_dir() else path.name,
                ),
                plan.domain, plan.quality_rules, plan.session_isolation,
            )
            for index, plan in enumerate(plans)
            for file_index, (split, path) in enumerate(plan.files)
        ]
        if workers == 1 or len(jobs) == 1:
            results = [_convert_file(job) for job in jobs]
        else:
            with ProcessPoolExecutor(
                max_workers=min(workers, len(jobs)), mp_context=get_context("spawn"),
            ) as pool:
                results = list(pool.map(_convert_file, jobs))

        manifests = []
        offset = 0
        for plan in plans:
            end = offset + len(plan.files)
            destination = stage / "datasets" / plan.name
            manifests.append(_finalize_dataset(plan, results[offset:end], destination,
                                               preserve_turns=preserve_turns))
            if plan.options.get("document_id_field") and plan.options.get("group_field"):
                verify_manifest(destination, require_split_identities=True)
            offset = end
        with FileLock(output / ".nanochat-convert.lock"):
            _check_destinations(plans, output)
            for plan, manifest in zip(plans, manifests):
                if plan.session_isolation:
                    verify_manifest(stage / "datasets" / plan.name, reject_cross_split=True,
                                    require_split_identities=False)
                    if manifest["source_fingerprint"] != _source_fingerprint_for_plan(plan):
                        raise ValueError(f"Source file changed during conversion: {plan.name}")
            for plan in plans:
                (stage / "datasets" / plan.name).rename(output / plan.name)

    return manifests
