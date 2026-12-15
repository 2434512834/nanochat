"""Read verified offline Token shards by their original Parquet row positions.

The reader keeps the dataset's physical shard and row-group order. The Base
loader can therefore use its existing shuffle, Best-Fit, and replay references
while replacing Parquet text decoding and tokenization with ``read_row_group``.
Verification is intentionally done once when the reader is created.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

import pyarrow.parquet as pq

from data.parquet.token_cache import verify_token_cache


_VERIFICATION_STAT_SETTLE_NS = 1_000_000_000
_VERIFIED_BINDINGS = OrderedDict()
_VERIFIED_BINDINGS_LOCK = threading.RLock()
_MAX_VERIFIED_BINDINGS = 16


def _file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _require_same_file(path, identity, stream=None):
    try:
        same_path = _file_identity(path.stat()) == identity
    except FileNotFoundError:
        same_path = False
    if not same_path or (stream is not None and _file_identity(os.fstat(stream.fileno())) != identity):
        raise ValueError(f"Verified Token cache file changed: {path}")


def _verification_inventory(dataset, cache):
    """Bind all files checked by verify_token_cache, including other splits.

    Only a small digest is retained between readers. Directory membership is
    included so added or removed files invalidate the full byte verification.
    """
    digest = hashlib.sha256()
    files = set(cache.rglob("*"))
    files = {path for path in files if path.is_file()}
    source_manifest = dataset / "manifest.json"
    source_bytes = source_manifest.read_bytes()
    source = json.loads(source_bytes)
    files.add(source_manifest)
    files.update(dataset.rglob("*.parquet"))
    for relative in source.get("audit_integrity", {}):
        path = dataset / relative
        if not path.resolve().is_relative_to(dataset):
            raise ValueError(f"Dataset audit path escapes directory: {relative}")
        files.add(path)
    # Read the small manifests even on a hit, rather than trusting timestamps
    # for changes to the inventory that defines the verification boundary.
    digest.update(source_bytes)
    digest.update((cache / "manifest.json").read_bytes())
    stable = os.name != "nt"
    now = time.time_ns()
    for path in sorted(files):
        identity = _file_identity(path.stat())
        link_identity = _file_identity(path.lstat())
        digest.update(str(path).encode("utf-8"))
        digest.update(repr((identity, link_identity)).encode("ascii"))
        # Match the loader's existing protection for files written within a
        # filesystem timestamp tick, and never reuse Windows creation ctime.
        stable &= now - identity[-1] >= _VERIFICATION_STAT_SETTLE_NS
    return digest.hexdigest(), stable


def _tokenizer_identity(tokenizer):
    return (
        hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest(),
        tokenizer.get_bos_token_id(), tokenizer.get_vocab_size(),
        json.dumps(tokenizer.get_encoding_versions(), sort_keys=True, separators=(",", ":")),
    )


def _verify_unchanged_binding(cache, dataset, tokenizer):
    """Reuse a full byte check only while its complete file identity is intact."""
    tokenizer_identity = _tokenizer_identity(tokenizer)
    key = os.getpid(), str(dataset), str(cache), tokenizer_identity
    with _VERIFIED_BINDINGS_LOCK:
        before, stable = _verification_inventory(dataset, cache)
        previous = _VERIFIED_BINDINGS.pop(key, None)
        if not stable or previous != before:
            verify_token_cache(cache, dataset, tokenizer)
        after, _ = _verification_inventory(dataset, cache)
        if before != after or tokenizer_identity != _tokenizer_identity(tokenizer):
            raise ValueError("Token cache binding changed during verification")
        if stable:
            _VERIFIED_BINDINGS[key] = after
            while len(_VERIFIED_BINDINGS) > _MAX_VERIFIED_BINDINGS:
                _VERIFIED_BINDINGS.popitem(last=False)


@dataclass
class _Shard:
    source_path: Path
    token_path: Path
    index_path: Path
    offsets: array
    lengths: array
    index_line_offsets: array
    row_group_starts: tuple[int, ...]
    row_group_lengths: tuple[int, ...]
    source_identity: tuple
    token_identity: tuple
    index_identity: tuple


class TokenCacheReader:
    """Verified random access to cached documents in Base physical row order.

    ``bindings`` contains ``(dataset_dir, cache_dir)`` pairs. All selected
    datasets must have caches. ``parquet_paths`` is the exact ordered path list
    used by the Base loader, including when multiple datasets are combined.
    The public ``fingerprint`` binds cache contents and that path-independent
    order, making it suitable for dataloader resume configuration.
    """

    def __init__(
        self,
        bindings: Sequence[tuple[str | Path, str | Path]],
        tokenizer,
        split: str,
        parquet_paths: Sequence[str | Path],
        *,
        max_open_shards: int = 8,
    ):
        if not bindings:
            raise ValueError("Token cache reader requires at least one dataset/cache binding")
        if max_open_shards < 1:
            raise ValueError("max_open_shards must be positive")
        self.max_open_shards = max_open_shards
        self._open: OrderedDict[int, BinaryIO] = OrderedDict()
        self._closed = False
        available: dict[Path, tuple[_Shard, int, str]] = {}
        manifest_hashes = []
        for binding_index, (dataset_dir, cache_dir) in enumerate(bindings):
            dataset = Path(dataset_dir).resolve()
            cache = Path(cache_dir).resolve()
            manifest_path = cache / "manifest.json"
            manifest_identity = _file_identity(manifest_path.stat())
            manifest_bytes = manifest_path.read_bytes()
            manifest = json.loads(manifest_bytes)
            pending = []
            for entry in manifest.get("splits", {}).get(split, {}).get("shards", ()):
                relative = entry["source_shard"]
                source_path = (dataset / relative).resolve()
                token_path, index_path = ((cache / entry[key]).resolve() for key in ("token_file", "index_file"))
                if not source_path.is_relative_to(dataset) or not all(
                    path.is_relative_to(cache) for path in (token_path, index_path)
                ):
                    raise ValueError(f"Token cache or source path escapes its dataset: {relative}")
                files = (source_path, token_path, index_path)
                pending.append((relative, files, tuple(_file_identity(path.stat()) for path in files)))
            _verify_unchanged_binding(cache, dataset, tokenizer)
            _require_same_file(manifest_path, manifest_identity)
            manifest_hashes.append(hashlib.sha256(manifest_bytes).hexdigest())
            if split not in manifest["splits"]:
                raise ValueError(f"Token cache has no {split!r} split: {cache}")
            for relative, files, identities in pending:
                source_path = files[0]
                if source_path in available:
                    raise ValueError(f"Repeated Token cache source shard: {relative}")
                for path, identity in zip(files, identities):
                    _require_same_file(path, identity)
                shard = self._index_shard(*files, *identities)
                for path, identity in zip(files, identities):
                    _require_same_file(path, identity)
                available[source_path] = shard, binding_index, relative

        order = []
        self._shards = []
        self.parquet_paths = []
        for parquet_path in parquet_paths:
            source_path = Path(parquet_path).resolve()
            if source_path not in available:
                raise ValueError(f"No Token cache shard for Parquet path: {source_path}")
            shard, binding_index, relative = available.pop(source_path)
            self._shards.append(shard)
            self.parquet_paths.append(str(source_path))
            order.append((binding_index, relative))
        if available:
            raise ValueError("Token cache split has shards missing from the Base loader path list")
        payload = json.dumps(
            {"split": split, "cache_manifest_sha256": manifest_hashes, "shard_order": order},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        self.fingerprint = hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _index_shard(source_path, token_path, index_path, source_identity, token_identity, index_identity):
        offsets = array("Q")
        lengths = array("I")
        line_offsets = array("Q")
        with index_path.open("rb") as stream:
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line:
                    break
                line_offsets.append(position)
                row = json.loads(line.decode("utf-8"))
                offsets.append(row["token_offset"])
                lengths.append(row["token_length"])
        with pq.ParquetFile(source_path) as parquet:
            metadata = parquet.metadata
            group_lengths = tuple(metadata.row_group(i).num_rows for i in range(metadata.num_row_groups))
        starts = []
        cursor = 0
        for length in group_lengths:
            starts.append(cursor)
            cursor += length
        if cursor != len(offsets):
            raise ValueError(f"Token cache index and Parquet row groups disagree: {source_path}")
        return _Shard(source_path, token_path, index_path, offsets, lengths,
                      line_offsets, tuple(starts), group_lengths,
                      source_identity, token_identity, index_identity)

    def _token_stream(self, shard_index: int) -> BinaryIO:
        if self._closed:
            raise ValueError("Token cache reader is closed")
        if shard_index in self._open:
            self._open.move_to_end(shard_index)
            return self._open[shard_index]
        stream = self._shards[shard_index].token_path.open("rb", buffering=0)
        self._open[shard_index] = stream
        if len(self._open) > self.max_open_shards:
            _, old_stream = self._open.popitem(last=False)
            old_stream.close()
        return stream

    def _shard_and_group(self, shard_index, row_group_index):
        if self._closed:
            raise ValueError("Token cache reader is closed")
        if not 0 <= shard_index < len(self._shards):
            raise IndexError(f"shard {shard_index} outside Token cache")
        shard = self._shards[shard_index]
        if not 0 <= row_group_index < len(shard.row_group_lengths):
            raise IndexError(f"row group {row_group_index} outside shard {shard_index}")
        return shard, shard.row_group_starts[row_group_index], shard.row_group_lengths[row_group_index]

    def _read_tokens(self, shard_index, shard, start, count):
        _require_same_file(shard.source_path, shard.source_identity)
        _require_same_file(shard.index_path, shard.index_identity)
        _require_same_file(shard.token_path, shard.token_identity)
        stream = self._token_stream(shard_index)
        _require_same_file(shard.token_path, shard.token_identity, stream)
        stream.seek(4 * start)
        payload = stream.read(4 * count)
        _require_same_file(shard.token_path, shard.token_identity, stream)
        if len(payload) != 4 * count:
            raise ValueError(f"Unexpected end of Token cache shard: {shard.token_path}")
        tokens = array("I")
        tokens.frombytes(payload)
        if sys.byteorder != "little":
            tokens.byteswap()
        return tokens

    def get_document(self, shard_index: int, row_group_index: int, row_index: int) -> list[int]:
        """Return BOS-prefixed Token IDs for one row inside a Parquet row group."""
        shard, first, count = self._shard_and_group(shard_index, row_group_index)
        if not 0 <= row_index < count:
            raise IndexError(f"row {row_index} outside row group {row_group_index}")
        row = first + row_index
        return self._read_tokens(shard_index, shard, shard.offsets[row], shard.lengths[row]).tolist()

    def read_row_group(self, shard_index: int, row_group_index: int) -> list[list[int]]:
        """Return cached documents in the same order as ``read_row_group``."""
        shard, first, count = self._shard_and_group(shard_index, row_group_index)
        if count == 0:
            return []
        start = shard.offsets[first]
        last = first + count - 1
        length = shard.offsets[last] + shard.lengths[last] - start
        tokens = self._read_tokens(shard_index, shard, start, length)
        return [tokens[shard.offsets[row] - start:shard.offsets[row] - start + shard.lengths[row]].tolist()
                for row in range(first, first + count)]

    def get_document_by_ref(self, ref: Sequence[int]) -> list[int]:
        """Resolve a stateful Base reference ``(epoch, shard, group, row)``."""
        if len(ref) != 4:
            raise ValueError("Base document reference must have four fields")
        _, shard_index, group_index, row_index = ref
        return self.get_document(shard_index, group_index, row_index)

    def get_provenance_by_ref(self, ref: Sequence[int]) -> dict:
        """Read source and domain labels for an audited physical document."""
        if len(ref) != 4:
            raise ValueError("Base document reference must have four fields")
        _, shard_index, group_index, row_index = ref
        shard, first, count = self._shard_and_group(shard_index, group_index)
        if not 0 <= row_index < count:
            raise IndexError(f"row {row_index} outside row group {group_index}")
        _require_same_file(shard.source_path, shard.source_identity)
        _require_same_file(shard.index_path, shard.index_identity)
        with shard.index_path.open("rb") as stream:
            _require_same_file(shard.index_path, shard.index_identity, stream)
            stream.seek(shard.index_line_offsets[first + row_index])
            row = json.loads(stream.readline().decode("utf-8"))
            _require_same_file(shard.index_path, shard.index_identity, stream)
        return {name: row[name] for name in ("sample_id", "source_id", "domain")}

    def close(self) -> None:
        for stream in self._open.values():
            stream.close()
        self._open.clear()
        self._closed = True

    def __enter__(self) -> "TokenCacheReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
