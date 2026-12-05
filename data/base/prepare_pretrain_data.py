"""Convert raw text and structured data and publish nanochat ``text`` Parquet shards.

The command is deliberately local and fail-closed: it never downloads data,
never silently skips malformed records, and publishes only after source files
and every generated shard have been revalidated.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.raw_records import JSON_WRAPPERS, STRUCTURED_SUFFIXES, decode_csv_fields, iter_structured_rows
from nanochat.data_quality.article_lineage import article_keys, record_metadata
from nanochat.data_quality.text_cleaning import normalize_pretrain_text
from nanochat.data_quality.unicode_controls import UNICODE_POLICY_VERSION
from nanochat.data_loaders.dataset import (
    MAX_SHARD,
    index_to_filename,
    list_parquet_files,
)
from nanochat.data_quality.data_catalog import (
    governance_catalog_binding,
    load_verified_data_catalog_snapshot,
)
from nanochat.data_quality.data_integrity import (
    PRETRAIN_TEXT_PARQUET_MANIFEST,
    PRETRAIN_TEXT_PARQUET_SCHEMA,
    stat_signature,
    validate_pretrain_text_parquet_manifest,
)
from nanochat.fingerprints import (
    canonical_report_fingerprint,
    content_file_entries,
    content_file_set_fingerprint_from_entries,
    is_sha256_fingerprint,
    sha256_file,
    strict_json_loads,
)

SCHEMA = PRETRAIN_TEXT_PARQUET_SCHEMA
MANIFEST_FILENAME = PRETRAIN_TEXT_PARQUET_MANIFEST
SUPPORTED_SUFFIXES = (".txt", *STRUCTURED_SUFFIXES)
TEXT_SCHEMA = pa.schema([pa.field("text", pa.string(), nullable=False)])


DEFAULT_TXT_DOCUMENT_MAX_BYTES = 64 * 1024 * 1024


def _argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--train-input",
        action="append",
        required=True,
        help="raw train file/directory; repeat for multiple sources",
    )
    parser.add_argument(
        "--val-input",
        action="append",
        default=[],
        help="explicit raw validation file/directory; repeat as needed",
    )
    parser.add_argument("--output-dir", required=True, help="new Parquet output directory")
    parser.add_argument(
        "--data-catalog",
        default="",
        help="frozen eligible governance catalog whose admitted rows become Parquet",
    )
    parser.add_argument(
        "--data-catalog-root",
        default="",
        help="non-symlink root containing catalog source and benchmark snapshots",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default="",
        help=(
            "authenticated tokenizer artifact used to recompute catalog token counts; "
            "required with --data-catalog"
        ),
    )
    parser.add_argument("--text-field", default="text", help="text column or dotted object field")
    parser.add_argument(
        "--txt-mode",
        choices=("document", "line", "paragraph", "chunk"),
        default="document",
        help="TXT boundaries: whole file, nonempty line, blank-line paragraph, or character chunk",
    )
    parser.add_argument(
        "--txt-document-max-bytes", type=int, default=DEFAULT_TXT_DOCUMENT_MAX_BYTES,
        help="largest TXT file allowed in document mode (default 64 MiB)",
    )
    parser.add_argument("--txt-chunk-chars", type=int, default=65536, help="maximum characters in chunk mode")
    parser.add_argument("--chars-per-shard", type=int, default=250_000_000)
    parser.add_argument("--row-group-size", type=int, default=1024)
    parser.add_argument("--compression-level", type=int, default=3)
    parser.add_argument(
        "--deduplicate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="exact deduplication for catalog-bound or augmented data",
    )
    parser.add_argument("--progress-every", type=int, default=100_000)
    parser.add_argument(
        "--verify-source-hash",
        action="store_true",
        help="Re-read each source to verify its streaming SHA256 before publishing.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _validate_args(parser, args):
    if args.chars_per_shard < 1 or args.row_group_size < 1:
        parser.error("--chars-per-shard and --row-group-size must be positive")
    if not 1 <= args.compression_level <= 22:
        parser.error("--compression-level must be in [1, 22]")
    if not (args.val_input or args.data_catalog):
        parser.error("--val-input is required unless using --data-catalog with explicit splits")
    if args.progress_every < 0:
        parser.error("--progress-every must be non-negative")
    if args.txt_document_max_bytes <= 0:
        parser.error("--txt-document-max-bytes must be positive")
    if args.txt_chunk_chars <= 0:
        parser.error("--txt-chunk-chars must be positive")
    if not args.text_field or any(not part for part in args.text_field.split(".")):
        parser.error("--text-field must be a non-empty dotted field path")
    if bool(args.data_catalog) != bool(args.data_catalog_root):
        parser.error("--data-catalog and --data-catalog-root must be provided together")
    if args.data_catalog:
        if not args.tokenizer_dir:
            parser.error("catalog-bound conversion requires --tokenizer-dir")
        if args.val_input:
            parser.error("catalog-bound conversion derives train/val from catalog splits")
        if args.deduplicate is False:
            parser.error("catalog-bound conversion requires --deduplicate")
        if args.txt_mode != "document":
            parser.error("catalog-bound JSONL conversion requires --txt-mode=document")
    elif args.tokenizer_dir:
        parser.error("--tokenizer-dir is only used with --data-catalog")


def parse_args(argv=None):
    parser = _argument_parser(__doc__)
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    if args.deduplicate and not args.data_catalog:
        parser.error("--deduplicate requires --data-catalog")
    return args


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def discover_sources(raw_paths, *, output_dir: Path):
    sources = []
    input_roots = []
    for raw_path in raw_paths:
        lexical_path = Path(raw_path).expanduser()
        if lexical_path.is_symlink():
            raise ValueError(f"input path must not be a symbolic link: {lexical_path}")
        path = lexical_path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"input path not found: {path}")
        if _is_within(path, output_dir):
            raise ValueError(f"input path must not be inside output directory: {path}")
        input_roots.append(path)
        if path.is_dir():
            if _is_within(output_dir, path):
                raise ValueError(f"output directory must not be inside input directory: {path}")
            for candidate in sorted(path.rglob("*")):
                if candidate.is_symlink():
                    raise ValueError(f"input directory contains a symbolic link: {candidate}")
                if candidate.is_file() and candidate.name.lower().endswith(SUPPORTED_SUFFIXES):
                    resolved_candidate = candidate.resolve()
                    if not _is_within(resolved_candidate, path):
                        raise ValueError(f"input file escapes its source directory: {candidate}")
                    sources.append(resolved_candidate)
        elif path.is_file() and path.name.lower().endswith(SUPPORTED_SUFFIXES):
            if path == output_dir:
                raise ValueError("output directory must differ from every input file")
            sources.append(path)
        else:
            raise ValueError(
                f"unsupported input {path}; expected a directory or {sorted(SUPPORTED_SUFFIXES)}"
            )
    if not sources:
        raise ValueError("input paths contain no supported text/JSON files")
    if len(set(sources)) != len(sources):
        raise ValueError("the same source file was selected more than once")
    return tuple(sources), tuple(input_roots)


def _resolve_output_dir(raw_path: str) -> Path:
    """Resolve an output path without making a leaf symlink look like a directory."""
    path = Path(raw_path).expanduser()
    if path.is_symlink():
        raise ValueError(f"refusing to publish through symlink output directory: {path}")
    lexical = path.absolute()
    resolved = lexical.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    if _is_within(lexical, repo_root) or _is_within(resolved, repo_root):
        raise ValueError("prepared Parquet data must be written outside the source repository")
    return resolved


def _source_signature(path):
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"source file disappeared during conversion: {path}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError(f"source is not a regular file: {path}")
    return stat_signature(info)


def _verify_source_signature(path, expected):
    if _source_signature(path) != expected:
        raise RuntimeError(f"source file changed during conversion: {path}")


@contextmanager
def _open_pinned_source(path, expected_signature):
    _verify_source_signature(path, expected_signature)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        if stat_signature(os.fstat(handle.fileno())) != expected_signature:
            raise RuntimeError(f"source file changed before reading: {path}")
        yield handle
        if stat_signature(os.fstat(handle.fileno())) != expected_signature:
            raise RuntimeError(f"source file changed while reading: {path}")
        _verify_source_signature(path, expected_signature)


class _SourceBytes(io.RawIOBase):
    """Feed raw bytes to the text decoder while hashing that same stream."""

    def __init__(self, handle, digest):
        super().__init__()
        self.handle = handle
        self.digest = digest
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.handle.readinto(buffer)
        if count:
            self.bytes_read += count
            if self.digest is not None:
                self.digest.update(memoryview(buffer)[:count])
        return count


def _source_records(paths, roles, signatures, digests):
    return [
        {
            "path": str(path),
            "roles": sorted(roles[path]),
            "bytes": signatures[path][2],
            "sha256": digests[path],
        }
        for path in paths
    ]


def _rehash_source_snapshots(signatures, digests):
    for path, signature in signatures.items():
        digest = hashlib.sha256()
        with _open_pinned_source(path, signature) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != digests[path]:
            raise RuntimeError(f"source SHA256 changed during conversion: {path}")


def _load_catalog_token_counter(tokenizer_dir):
    from nanochat.tokenizer.tokenizer import RustBPETokenizer

    lexical_path = Path(os.path.abspath(os.fspath(Path(tokenizer_dir).expanduser())))
    current = Path(lexical_path.anchor)
    for part in lexical_path.parts[1:]:
        current = current / part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError as exc:
            raise ValueError(f"tokenizer directory does not exist: {current}") from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"tokenizer directory must not contain symlinks: {current}")
    resolved = lexical_path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"tokenizer directory must be a directory: {resolved}")
    tokenizer = RustBPETokenizer.from_directory(resolved)
    fingerprint = tokenizer.semantic_fingerprint
    if not is_sha256_fingerprint(fingerprint):
        raise RuntimeError("loaded tokenizer has no authenticated semantic fingerprint")
    return (lambda text: len(tokenizer.encode_ordinary(text))), fingerprint


def _catalog_conversion_context(args):
    if not args.data_catalog:
        return None
    token_counter, tokenizer_fingerprint = _load_catalog_token_counter(args.tokenizer_dir)
    catalog, file_identity, verification = load_verified_data_catalog_snapshot(
        args.data_catalog,
        source_root=args.data_catalog_root,
        token_counter=token_counter,
        tokenizer_fingerprint=tokenizer_fingerprint,
        require_frozen=True,
        require_training_eligible=True,
    )
    manifest = catalog["training_manifest"]
    if manifest["training_splits"] != ["train"]:
        raise ValueError(
            "catalog-bound conversion requires train to be the sole formal training split; "
            "validation remains an admitted holdout in catalog.documents"
        )
    field_mapping = catalog["contracts"]["field_mapping"]
    if args.text_field != field_mapping["text"]:
        raise ValueError(
            "--text-field differs from the authenticated data-catalog field mapping: "
            f"{args.text_field!r} != {field_mapping['text']!r}"
        )

    source_root = Path(args.data_catalog_root).expanduser().resolve(strict=True)
    source_paths = []
    logical_by_path = {}
    for snapshot in catalog["sources"]:
        if snapshot["lines"] < 1:
            raise ValueError("catalog-bound conversion does not permit empty source snapshots")
        lexical_path = source_root.joinpath(*snapshot["logical_path"].split("/"))
        current = source_root
        for part in snapshot["logical_path"].split("/"):
            current = current / part
            if stat.S_ISLNK(os.lstat(current).st_mode):
                raise ValueError(f"catalog source path must not contain symlinks: {current}")
        path = lexical_path.resolve(strict=True)
        try:
            path.relative_to(source_root)
        except ValueError as exc:
            raise ValueError("catalog source path escapes --data-catalog-root") from exc
        if path.suffix.lower() != ".jsonl":
            raise ValueError("catalog-bound conversion currently accepts JSONL sources only")
        source_paths.append(path)
        logical_by_path[path] = snapshot["logical_path"]

    documents_by_path = {snapshot["logical_path"]: {} for snapshot in catalog["sources"]}
    split_counts = {"train": 0, "val": 0}
    for document in catalog["documents"]:
        logical_path = document["location"]["logical_path"]
        line_number = document["location"]["line"]
        if logical_path not in documents_by_path:
            raise ValueError("catalog document refers to an unknown source snapshot")
        if line_number in documents_by_path[logical_path]:
            raise ValueError("catalog contains duplicate source line locations")
        if document["split"] not in {"train", "val"}:
            raise ValueError("catalog-bound conversion permits only train/val document splits")
        documents_by_path[logical_path][line_number] = document
        if document["admission"]["status"] == "admitted":
            split_counts[document["split"]] += 1
    if any(count < 1 for count in split_counts.values()):
        raise ValueError("catalog-bound conversion requires admitted train and val documents")

    return {
        "catalog": catalog,
        "binding": governance_catalog_binding(file_identity, verification),
        "source_paths": tuple(source_paths),
        "logical_by_path": logical_by_path,
        "snapshot_by_logical": {
            snapshot["logical_path"]: snapshot for snapshot in catalog["sources"]
        },
        "documents_by_path": documents_by_path,
    }


def _extract_text(record, field, *, source, csv_column=False):
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        raise ValueError(f"{source}: expected a string or record")
    value = record
    for part in ([field] if csv_column else field.split(".")):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"{source}: missing text field {field!r}")
        value = value[part]
    if not isinstance(value, str):
        raise ValueError(f"{source}: text field {field!r} must be a string")
    return value


def _has_dotted_field(record, field):
    value = record
    for part in field.split("."):
        if not isinstance(value, dict) or part not in value:
            return False
        value = value[part]
    return True


def _json_wrapper(record, *, source, text_field):
    if _has_dotted_field(record, text_field):
        return None
    keys = [key for key in JSON_WRAPPERS if key in record]
    if len(keys) > 1:
        raise ValueError(f"{source}: ambiguous JSON dataset wrappers {keys}; keep exactly one wrapper field")
    if keys and not isinstance(record[keys[0]], list):
        raise ValueError(f"{source}: JSON field {keys[0]!r} must be a list")
    return keys[0] if keys else None


def iter_documents(
    path: Path, *, text_field: str, txt_mode: str, txt_chunk_chars=65536,
    expected_signature=None, digest=None, txt_document_max_bytes=DEFAULT_TXT_DOCUMENT_MAX_BYTES,
    with_lineage=False,
):
    csv_column = path.suffix.lower() == ".csv"

    def extract(source, row):
        text = _extract_text(row, text_field, source=source, csv_column=csv_column)
        if with_lineage:
            if csv_column:
                decode_csv_fields(row, ("metadata", "source_group_ids", "parent_document_ids"), source=source)
            metadata = record_metadata(row, source=source) if isinstance(row, dict) else {}
            return source, text, metadata
        return source, text

    signature = _source_signature(path) if expected_signature is None else expected_signature
    is_txt = path.suffix.lower() == ".txt"
    if with_lineage and is_txt and digest is None:
        digest = hashlib.sha256()
    with _open_pinned_source(path, signature) as raw:
        if path.suffix.lower() == ".parquet":
            if digest is not None:
                for chunk in iter(lambda: raw.read(1024 * 1024), b""):
                    digest.update(chunk)
                raw.seek(0)
            for source, row in iter_structured_rows(path, raw=raw):
                yield extract(source, row)
            return
        if with_lineage and is_txt:
            raw_hash, article_hash = _txt_article_identity(raw)
            raw.seek(0)
        source_bytes = _SourceBytes(raw, digest)
        with io.BufferedReader(source_bytes) as handle:
            if path.suffix.lower() == ".txt":
                if txt_mode == "document" and signature[2] > txt_document_max_bytes:
                    raise ValueError(
                        f"{path}: TXT document exceeds --txt-document-max-bytes "
                        f"({signature[2]} > {txt_document_max_bytes}); use --txt-mode chunk "
                        "or raise the limit explicitly to keep one document"
                    )
                with io.TextIOWrapper(handle, encoding="utf-8", newline="") as text:
                    for source, document in _iter_txt_documents(
                        text, path, txt_mode, txt_chunk_chars, signature[2],
                    ):
                        if with_lineage:
                            yield source, document, {"source_article_sha256": article_hash}
                        else:
                            yield source, document
                if with_lineage and digest.hexdigest() != raw_hash:
                    raise RuntimeError(f"{path}: TXT article changed while reading")
            else:
                rows = iter_structured_rows(
                    path, raw=handle, wrappers=JSON_WRAPPERS,
                    select_wrapper=lambda row: _json_wrapper(row, source=path, text_field=text_field),
                )
                for source, row in rows:
                    yield extract(source, row)
        if source_bytes.bytes_read != signature[2]:
            raise RuntimeError(f"source byte count changed while reading: {path}")


def _txt_article_identity(raw):
    """Hash one full TXT article with NFC and universal line endings."""
    raw_hash = hashlib.sha256()
    article_hash = hashlib.sha256()
    with io.TextIOWrapper(io.BufferedReader(_SourceBytes(raw, raw_hash)), encoding="utf-8-sig") as stream:
        for line in stream:
            article_hash.update(unicodedata.normalize("NFC", line).encode("utf-8"))
    return raw_hash.hexdigest(), article_hash.hexdigest()


def _remove_line_ending(text):
    if text.endswith("\r\n"):
        return text[:-2]
    return text[:-1] if text.endswith(("\r", "\n")) else text


def _iter_txt_documents(handle, path, mode, chunk_chars, source_bytes):
    if mode == "document":
        text = handle.read(source_bytes + 1)
        if len(text) > source_bytes:
            raise RuntimeError(f"{path}: TXT document exceeded the read limit")
        yield str(path), text
    elif mode == "chunk":
        if chunk_chars <= 0:
            raise ValueError("TXT chunk size must be positive")
        for index, chunk in enumerate(iter(lambda: handle.read(chunk_chars), ""), 1):
            if chunk.strip():
                yield f"{path}:{index}", chunk
    elif mode == "line":
        for index, line in enumerate(handle, 1):
            if line.strip():
                yield f"{path}:{index}", _remove_line_ending(line)
    else:
        paragraph = []
        for index, line in enumerate(handle, 1):
            if line.strip():
                if not paragraph:
                    start = index
                paragraph.append(line)
            elif paragraph:
                yield f"{path}:{start}", _remove_line_ending("".join(paragraph))
                paragraph.clear()
        if paragraph:
            yield f"{path}:{start}", _remove_line_ending("".join(paragraph))

class ExactDeduplicator:
    def __init__(self, path: Path, enabled: bool, *, track_splits=False):
        self.enabled = enabled
        self.track_splits = track_splits
        self.connection = None
        if enabled or track_splits:
            self.connection = sqlite3.connect(path)
            self.connection.execute("PRAGMA journal_mode=MEMORY")
            self.connection.execute("PRAGMA synchronous=OFF")
            self.connection.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
            self.connection.execute(
                "CREATE TABLE articles (identity TEXT PRIMARY KEY, split TEXT, source TEXT) WITHOUT ROWID"
            )
            if track_splits:
                self.connection.execute(
                    "CREATE TABLE placements (digest BLOB PRIMARY KEY, split TEXT NOT NULL) WITHOUT ROWID"
                )

    def check_split(self, digest: bytes, split: str, *, source: str):
        if not self.track_splits:
            return
        self.connection.execute("INSERT OR IGNORE INTO placements VALUES (?, ?)", (digest, split))
        stored_split, = self.connection.execute(
            "SELECT split FROM placements WHERE digest = ?", (digest,),
        ).fetchone()
        if stored_split != split:
            raise ValueError(
                f"{source}: identical text appears in both training and validation inputs"
            )

    def check_article(self, metadata, split, *, source):
        keys = article_keys(metadata, source=source)
        for identity in sorted(keys):
            key = json.dumps(identity, ensure_ascii=False)
            self.connection.execute("INSERT OR IGNORE INTO articles VALUES (?, ?, ?)", (key, split, source))
            previous_split, previous_source = self.connection.execute(
                "SELECT split, source FROM articles WHERE identity = ?", (key,)
            ).fetchone()
            if previous_split != split:
                raise ValueError(
                    f"article overlaps train and validation ({key}): {previous_source} and {source}"
                )
        return bool(keys)

    def admit(self, digest: bytes) -> bool:
        if not self.enabled:
            return True
        if self.connection is None:
            raise RuntimeError("enabled exact deduplicator has no database connection")
        cursor = self.connection.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,))
        return cursor.rowcount == 1

    def close(self):
        connection, self.connection = self.connection, None
        if connection is not None:
            try:
                connection.commit()
            finally:
                connection.close()


class TextShardWriter:
    def __init__(
        self,
        output_dir: Path,
        *,
        split: str,
        row_group_size: int,
        chars_per_shard: int,
        compression_level: int,
    ):
        self.output_dir = output_dir
        self.split = split
        self.row_group_size = row_group_size
        self.chars_per_shard = chars_per_shard
        self.compression_level = compression_level
        self.buffer = []
        self.lineage_buffer = []
        self.lineage_file = None
        self.lineage_missing = 0
        self.lineage_shards = []
        self.writer = None
        self.path = None
        self.next_train_index = 0
        self.shard_documents = 0
        self.shard_characters = 0
        self.total_documents = 0
        self.total_characters = 0
        self.shards = []

    def _next_path(self):
        if self.split == "val":
            if self.shards:
                raise RuntimeError("validation output must use exactly one shard")
            return self.output_dir / index_to_filename(MAX_SHARD)
        if self.next_train_index >= MAX_SHARD:
            raise RuntimeError(
                f"too many train shards; shard index {MAX_SHARD} is reserved for validation"
            )
        path = self.output_dir / index_to_filename(self.next_train_index)
        self.next_train_index += 1
        return path

    def add(self, text: str, *, source, metadata):
        self.buffer.append(text)
        self.lineage_missing += not article_keys(metadata, source=source)
        self.lineage_buffer.append({
            "row": self.shard_documents, "split": self.split, "source": source, "metadata": metadata,
        })
        self.shard_documents += 1
        self.shard_characters += len(text)
        self.total_documents += 1
        self.total_characters += len(text)
        if len(self.buffer) >= self.row_group_size:
            self._flush_buffer()
        if self.split == "train" and self.shard_characters >= self.chars_per_shard:
            self._close_shard()

    def _flush_buffer(self):
        if not self.buffer:
            return
        if self.writer is None:
            self.path = self._next_path()
            self.writer = pq.ParquetWriter(
                self.path,
                TEXT_SCHEMA,
                compression="zstd",
                compression_level=self.compression_level,
                use_dictionary=False,
                write_statistics=False,
            )
            self.lineage_file = self.path.with_suffix(".lineage.jsonl").open("w", encoding="utf-8", newline="\n")
        table = pa.Table.from_arrays(
            [pa.array(self.buffer, type=pa.string())],
            schema=TEXT_SCHEMA,
        )
        self.writer.write_table(table, row_group_size=self.row_group_size)
        for row in self.lineage_buffer:
            self.lineage_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
        self.buffer.clear()
        self.lineage_buffer.clear()

    def _close_shard(self):
        self._flush_buffer()
        if self.writer is None:
            return
        writer, self.writer = self.writer, None
        writer.close()
        path = self.path
        if path is None:
            raise RuntimeError("Parquet writer closed without an active shard path")
        self.lineage_file.close()
        self.lineage_file = None
        lineage_path = path.with_suffix(".lineage.jsonl")
        self.lineage_shards.append({
            "filename": lineage_path.name, "parquet": path.name, "split": self.split,
            "rows": self.shard_documents, "sha256": sha256_file(lineage_path),
        })
        parquet = pq.ParquetFile(path)
        self.shards.append(
            {
                "filename": path.name,
                "split": self.split,
                "documents": self.shard_documents,
                "characters": self.shard_characters,
                "row_groups": parquet.num_row_groups,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "arrow_schema": str(parquet.schema_arrow),
            }
        )
        self.path = None
        self.shard_documents = 0
        self.shard_characters = 0

    def close(self):
        self._close_shard()
        if self.total_documents == 0:
            raise ValueError(f"{self.split} split contains no clean documents")

    def abort(self):
        """Close a partially written shard so staging cleanup is portable."""
        self.buffer.clear()
        self.lineage_buffer.clear()
        if self.lineage_file is not None:
            self.lineage_file.close()
            self.lineage_file = None
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def _write_sources(
    sources,
    *,
    split,
    train_writer,
    val_writer,
    deduplicator,
    args,
    counters,
    source_signatures,
    source_digests,
    transform=None,
    clean_text=True,
):
    for path in sources:
        file_digest = hashlib.sha256()
        for source, text, metadata in iter_documents(
            path,
            text_field=args.text_field,
            txt_mode=args.txt_mode,
            txt_chunk_chars=args.txt_chunk_chars,
            expected_signature=source_signatures[path],
            digest=file_digest,
            txt_document_max_bytes=args.txt_document_max_bytes,
            with_lineage=True,
        ):
            counters["source_documents"] += 1
            deduplicator.check_article(metadata, split, source=source)
            if clean_text:
                try:
                    text = normalize_pretrain_text(text)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{source}: {exc}") from exc
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            deduplicator.check_split(digest, split, source=source)
            if not deduplicator.admit(digest):
                counters["duplicates_removed"] += 1
                continue
            if transform is not None:
                text = transform(text, split=split, source=source, digest=digest)
            (val_writer if split == "val" else train_writer).add(text, source=source, metadata=metadata)
            counters[f"{split}_documents"] += 1
            if args.progress_every and counters["source_documents"] % args.progress_every == 0:
                print(
                    "prepared "
                    f"{counters['source_documents']:,} source docs; "
                    f"train={counters['train_documents']:,}, "
                    f"val={counters['val_documents']:,}, "
                    f"duplicates={counters['duplicates_removed']:,}",
                    flush=True,
                )
        source_digests[path] = file_digest.hexdigest()


def _write_catalog_sources(
    context,
    *,
    train_writer,
    val_writer,
    deduplicator,
    args,
    counters,
    source_signatures,
    source_digests,
    transform=None,
):
    seen_locations = set()
    for path in context["source_paths"]:
        logical_path = context["logical_by_path"][path]
        expected_snapshot = context["snapshot_by_logical"][logical_path]
        expected_by_line = context["documents_by_path"][logical_path]
        file_digest = hashlib.sha256()
        byte_count = 0
        line_count = 0
        with _open_pinned_source(path, source_signatures[path]) as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                file_digest.update(raw_line)
                byte_count += len(raw_line)
                line_count = line_number
                location = (logical_path, line_number)
                document = expected_by_line.get(line_number)
                if document is None:
                    raise ValueError(
                        "catalog-bound source contains an ungoverned row: "
                        f"{logical_path}:{line_number}"
                    )
                if location in seen_locations:
                    raise RuntimeError("catalog-bound conversion encountered a source row twice")
                seen_locations.add(location)
                source = f"{logical_path}:{line_number}"
                row = strict_json_loads(raw_line, source=source)
                if not isinstance(row, dict):
                    raise ValueError(f"{source}: catalog source row must be a JSON object")
                raw_text = _extract_text(row, args.text_field, source=source)
                content_sha256 = "sha256:" + hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
                if content_sha256 != document["content_sha256"]:
                    raise ValueError(f"{source}: raw text differs from the frozen data catalog")
                try:
                    text = normalize_pretrain_text(raw_text)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{source}: {exc}") from exc
                normalized_sha256 = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
                if normalized_sha256 != document["normalized_sha256"]:
                    raise ValueError(f"{source}: normalized text differs from the data catalog")

                counters["source_documents"] += 1
                document_digest = hashlib.sha256(text.encode("utf-8")).digest()
                metadata = record_metadata(row, source=source)
                deduplicator.check_article(metadata, document["split"], source=source)
                deduplicator.check_split(document_digest, document["split"], source=source)
                admitted_by_converter = deduplicator.admit(document_digest)
                admitted_by_catalog = document["admission"]["status"] == "admitted"
                if admitted_by_converter != admitted_by_catalog:
                    raise ValueError(
                        f"{source}: converter dedup decision differs from the data catalog"
                    )
                if not admitted_by_catalog:
                    counters["duplicates_removed"] += 1
                    continue

                split = document["split"]
                if transform is not None:
                    text = transform(text, split=split, source=source, digest=document_digest)
                (val_writer if split == "val" else train_writer).add(text, source=source, metadata=metadata)
                counters[f"{split}_documents"] += 1
                if args.progress_every and counters["source_documents"] % args.progress_every == 0:
                    print(
                        "prepared catalog-bound "
                        f"{counters['source_documents']:,} source docs; "
                        f"train={counters['train_documents']:,}, "
                        f"val={counters['val_documents']:,}, "
                        f"duplicates={counters['duplicates_removed']:,}",
                        flush=True,
                    )
        actual_snapshot = {
            "logical_path": logical_path,
            "sha256": "sha256:" + file_digest.hexdigest(),
            "bytes": byte_count,
            "lines": line_count,
        }
        expected_identity = {
            key: expected_snapshot[key]
            for key in ("logical_path", "sha256", "bytes", "lines")
        }
        if actual_snapshot != expected_identity:
            raise ValueError(
                "catalog source byte snapshot differs during conversion: "
                f"expected={expected_identity}, actual={actual_snapshot}"
            )

        source_digests[path] = file_digest.hexdigest()

    expected_locations = {
        (logical_path, line_number)
        for logical_path, rows in context["documents_by_path"].items()
        for line_number in rows
    }
    if seen_locations != expected_locations:
        missing = sorted(expected_locations - seen_locations)[:10]
        raise ValueError(f"catalog-bound conversion omitted governed source rows: {missing}")


def _validate_generated(staging_dir: Path, shards):
    parquet_paths = list_parquet_files(str(staging_dir))
    splits = {shard["filename"]: shard["split"] for shard in shards}
    if set(splits.values()) != {"train", "val"}:
        raise ValueError("generated corpus must contain both train and val shards")
    for path in parquet_paths:
        parquet = pq.ParquetFile(path)
        if parquet.schema_arrow != TEXT_SCHEMA:
            raise ValueError(f"generated shard has unexpected schema: {path}")
        if parquet.metadata.num_rows <= 0:
            raise ValueError(f"generated shard has no rows: {path}")
    entries = content_file_entries(parquet_paths, root=staging_dir, splits=splits)
    return entries, content_file_set_fingerprint_from_entries(entries)


def _stable_manifest_identity(identity):
    if identity is None:
        return None
    return {key: value for key, value in identity.items() if key != "manifest_path"}


def _unique_sibling(path: Path, label: str) -> Path:
    for counter in range(1000):
        candidate = path.with_name(
            f".{path.name}.{label}.{os.getpid()}.{time.time_ns()}.{counter}"
        )
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise RuntimeError(f"could not allocate a {label} path next to {path}")


def _validate_published_identity(path: Path, expected_identity, *, label: str):
    try:
        current_identity = validate_pretrain_text_parquet_manifest(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"{label} failed manifest authentication: {path}") from exc
    if current_identity is None or _stable_manifest_identity(current_identity) != (
        _stable_manifest_identity(expected_identity)
    ):
        raise RuntimeError(f"{label} identity changed unexpectedly: {path}")
    return current_identity


def _activate_without_previous(staging_dir: Path, output_dir: Path, staged_identity) -> None:
    staging_dir.replace(output_dir)
    try:
        _validate_published_identity(output_dir, staged_identity, label="published output")
    except BaseException as validation_error:
        failed = _unique_sibling(output_dir, "failed")
        try:
            output_dir.replace(failed)
        except BaseException as preserve_error:
            raise RuntimeError(
                "published output failed validation and could not be moved out of the live path"
            ) from preserve_error
        raise RuntimeError(
            f"published output failed validation and was preserved for inspection at {failed}"
        ) from validation_error


def _publish(
    staging_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool,
    staged_identity,
):
    _validate_published_identity(staging_dir, staged_identity, label="staging directory")
    if output_dir.is_symlink():
        raise ValueError(f"refusing to replace symlink output directory: {output_dir}")
    if not output_dir.exists():
        _activate_without_previous(staging_dir, output_dir, staged_identity)
        return
    if not output_dir.is_dir():
        raise FileExistsError(f"output path is not a directory: {output_dir}")
    if not any(output_dir.iterdir()):
        output_dir.rmdir()
        _activate_without_previous(staging_dir, output_dir, staged_identity)
        return
    if not overwrite:
        raise FileExistsError(f"output directory is not empty: {output_dir}; pass --overwrite")
    try:
        existing_identity = validate_pretrain_text_parquet_manifest(output_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"refusing to overwrite unrecognized directory: {output_dir}") from exc
    if existing_identity is None:
        raise ValueError(f"refusing to overwrite unrecognized directory: {output_dir}")
    backup = _unique_sibling(output_dir, "backup")
    output_dir.replace(backup)
    try:
        _validate_published_identity(backup, existing_identity, label="backup directory")
    except BaseException as backup_error:
        try:
            backup.replace(output_dir)
        except BaseException as rollback_error:
            raise RuntimeError(
                "backup validation failed and automatic rollback also failed; "
                f"the previous output is preserved at {backup}"
            ) from rollback_error
        raise RuntimeError("existing output changed while it was being backed up") from backup_error
    try:
        staging_dir.replace(output_dir)
        _validate_published_identity(output_dir, staged_identity, label="published output")
    except BaseException as publish_error:
        failed = None
        try:
            if output_dir.exists() or output_dir.is_symlink():
                failed = _unique_sibling(output_dir, "failed")
                output_dir.replace(failed)
            backup.replace(output_dir)
        except BaseException as rollback_error:
            raise RuntimeError(
                "publish failed and automatic rollback also failed; "
                f"the previous output is preserved at {backup}"
            ) from rollback_error
        detail = f"; failed candidate preserved at {failed}" if failed is not None else ""
        raise RuntimeError(f"publish validation failed and previous output was restored{detail}") from (
            publish_error
        )
    try:
        _validate_published_identity(backup, existing_identity, label="backup cleanup")
    except BaseException as exc:
        print(
            f"warning: publish succeeded but old backup changed; preserving {backup}: {exc}",
            file=sys.stderr,
        )
        return
    try:
        shutil.rmtree(backup)
    except OSError as exc:
        # The new, fully validated output is already live.  Reporting the whole
        # operation as failed would invite a dangerous blind retry, especially
        # on Windows where open handles can delay directory deletion.
        print(
            f"warning: publish succeeded but old backup cleanup failed: {backup}: {exc}",
            file=sys.stderr,
        )


def main(argv=None):
    return convert(parse_args(argv))


def convert(args, *, transform=None, transform_report=None):
    output_dir = _resolve_output_dir(args.output_dir)
    catalog_context = _catalog_conversion_context(args)
    train_sources, _ = discover_sources(args.train_input, output_dir=output_dir)
    val_sources = ()
    if args.val_input:
        val_sources, _ = discover_sources(args.val_input, output_dir=output_dir)
    if catalog_context is not None:
        expected_sources = catalog_context["source_paths"]
        if set(train_sources) != set(expected_sources):
            missing = sorted(map(str, set(expected_sources) - set(train_sources)))
            unexpected = sorted(map(str, set(train_sources) - set(expected_sources)))
            raise ValueError(
                "catalog-bound inputs must exactly equal catalog source snapshots; "
                f"missing={missing}, unexpected={unexpected}"
            )
        train_sources = expected_sources
    overlap = set(train_sources) & set(val_sources)
    if overlap:
        raise ValueError(f"train/validation inputs overlap: {sorted(map(str, overlap))}")

    roles = {}
    if catalog_context is None:
        for path in train_sources:
            roles.setdefault(path, set()).add("train")
        for path in val_sources:
            roles.setdefault(path, set()).add("val")
    else:
        path_by_logical = {
            logical: path for path, logical in catalog_context["logical_by_path"].items()
        }
        for document in catalog_context["catalog"]["documents"]:
            roles.setdefault(path_by_logical[document["location"]["logical_path"]], set()).add(
                document["split"]
            )
    source_paths = tuple(sorted(roles))
    source_signatures = {path: _source_signature(path) for path in (*train_sources, *val_sources)}
    source_digests = {}
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging.", dir=output_dir.parent)
    )
    dedup_path = staging_dir / ".dedup.sqlite3"
    clean_text = catalog_context is not None or transform is not None
    deduplicate = clean_text and args.deduplicate is not False
    deduplicator = ExactDeduplicator(dedup_path, deduplicate, track_splits=True)
    train_writer = TextShardWriter(
        staging_dir,
        split="train",
        row_group_size=args.row_group_size,
        chars_per_shard=args.chars_per_shard,
        compression_level=args.compression_level,
    )
    val_writer = TextShardWriter(
        staging_dir,
        split="val",
        row_group_size=args.row_group_size,
        chars_per_shard=args.chars_per_shard,
        compression_level=args.compression_level,
    )
    counters = {
        "source_documents": 0,
        "train_documents": 0,
        "val_documents": 0,
        "duplicates_removed": 0,
    }
    published = False
    try:
        if catalog_context is not None:
            _write_catalog_sources(
                catalog_context,
                train_writer=train_writer,
                val_writer=val_writer,
                deduplicator=deduplicator,
                args=args,
                counters=counters,
                source_signatures=source_signatures,
                source_digests=source_digests,
                transform=transform,
            )
        elif val_sources:
            _write_sources(
                val_sources,
                split="val",
                train_writer=train_writer,
                val_writer=val_writer,
                deduplicator=deduplicator,
                args=args,
                counters=counters,
                source_signatures=source_signatures,
                source_digests=source_digests,
                transform=transform,
                clean_text=clean_text,
            )
        if catalog_context is None:
            _write_sources(
                train_sources,
                split="train",
                train_writer=train_writer,
                val_writer=val_writer,
                deduplicator=deduplicator,
                args=args,
                counters=counters,
                source_signatures=source_signatures,
                source_digests=source_digests,
                transform=transform,
                clean_text=clean_text,
            )
        train_writer.close()
        val_writer.close()
        if deduplicator is not None:
            deduplicator.close()
        if dedup_path.exists():
            dedup_path.unlink()

        shards = train_writer.shards + val_writer.shards
        output_entries, output_fingerprint = _validate_generated(staging_dir, shards)
        manifest = {
            "schema": SCHEMA,
            "source_files": _source_records(source_paths, roles, source_signatures, source_digests),
            "source_documents": counters["source_documents"],
            "text_field": args.text_field,
            "txt_mode": args.txt_mode,
            **({"txt_chunk_chars": args.txt_chunk_chars} if args.txt_mode == "chunk" else {}),
            "normalization": "strict-utf8+line-endings+NFC+layout-preserved" if clean_text else "none",
            "reserved_token_strings_removed": clean_text,
            "reserved_token_strings_policy": "escape_angle_brackets_v1" if clean_text else "none",
            "replacement_characters_rejected": clean_text,
            "control_characters_rejected": clean_text,
            "unicode_format_control_policy": (
                {"version": UNICODE_POLICY_VERSION, "blocked_documents": 0} if clean_text else None
            ),
            "deduplicate": deduplicate,
            "duplicates_removed": counters["duplicates_removed"],
            "split": (
                {
                    "method": "catalog",
                    "catalog_fingerprint": catalog_context["catalog"]["catalog_fingerprint"],
                }
                if catalog_context is not None
                else {"method": "explicit", "validation_inputs": len(val_sources)}
            ),
            "train_documents": train_writer.total_documents,
            "validation_documents": val_writer.total_documents,
            "train_characters": train_writer.total_characters,
            "validation_characters": val_writer.total_characters,
            "row_group_size": args.row_group_size,
            "target_characters_per_train_shard": args.chars_per_shard,
            "compression": "zstd",
            "compression_level": args.compression_level,
            "data_fingerprint_algorithm": "sha256-relative-path-split-content-v2",
            "data_fingerprint_files": output_entries,
            "data_fingerprint": output_fingerprint,
            "shards": shards,
            "article_isolation": {
                "schema": "nanochat.base_article_lineage.v1",
                "missing_lineage": {"train": train_writer.lineage_missing, "val": val_writer.lineage_missing},
                "sidecars": train_writer.lineage_shards + val_writer.lineage_shards,
            },
        }
        if transform_report is not None:
            manifest.update(transform_report())
        if catalog_context is not None:
            manifest["governance_catalog"] = catalog_context["binding"]
        manifest["report_fingerprint"] = canonical_report_fingerprint(manifest)
        manifest_path = staging_dir / MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staged_identity = validate_pretrain_text_parquet_manifest(staging_dir)
        if staged_identity is None:
            raise RuntimeError("generated custom pretrain manifest was not authenticated")
        if args.verify_source_hash:
            _rehash_source_snapshots(source_signatures, source_digests)
        # Re-discover directory roots to catch files added or removed while the
        # conversion was running, not just modifications to frozen paths.
        rediscovered_train, _ = discover_sources(args.train_input, output_dir=output_dir)
        rediscovered_val = ()
        if args.val_input:
            rediscovered_val, _ = discover_sources(args.val_input, output_dir=output_dir)
        if set(rediscovered_train) != set(train_sources) or set(rediscovered_val) != set(
            val_sources
        ):
            raise RuntimeError("source file set changed during conversion; refusing to publish")

        for path, signature in source_signatures.items():
            _verify_source_signature(path, signature)
        _publish(
            staging_dir,
            output_dir,
            overwrite=args.overwrite,
            staged_identity=staged_identity,
        )
        published = True
    finally:
        if deduplicator is not None:
            deduplicator.close()
        if not published and staging_dir.exists():
            train_writer.abort()
            val_writer.abort()
            shutil.rmtree(staging_dir)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
