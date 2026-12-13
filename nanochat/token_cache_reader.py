"""Read verified offline Token shards by their original Parquet row positions.

The reader keeps the dataset's physical shard and row-group order. The Base
loader can therefore use its existing shuffle, Best-Fit, and replay references
while replacing Parquet text decoding and tokenization with ``read_row_group``.
Verification is intentionally done once when the reader is created.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import sys
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq

from data.parquet.quality import sha256_file
from data.parquet.token_cache import verify_token_cache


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
        self._open: OrderedDict[int, tuple[object, mmap.mmap]] = OrderedDict()
        self._closed = False
        available: dict[Path, tuple[_Shard, int, str]] = {}
        manifest_hashes = []
        for binding_index, (dataset_dir, cache_dir) in enumerate(bindings):
            dataset = Path(dataset_dir).resolve()
            cache = Path(cache_dir).resolve()
            verify_token_cache(cache, dataset, tokenizer)
            manifest_path = cache / "manifest.json"
            manifest_hashes.append(sha256_file(manifest_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if split not in manifest["splits"]:
                raise ValueError(f"Token cache has no {split!r} split: {cache}")
            for entry in manifest["splits"][split]["shards"]:
                relative = entry["source_shard"]
                source_path = (dataset / relative).resolve()
                if not source_path.is_relative_to(dataset) or source_path in available:
                    raise ValueError(f"Invalid or repeated Token cache source shard: {relative}")
                shard = self._index_shard(source_path, cache / entry["token_file"], cache / entry["index_file"])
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
    def _index_shard(source_path: Path, token_path: Path, index_path: Path) -> _Shard:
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
                      line_offsets, tuple(starts), group_lengths)

    def _mapping(self, shard_index: int) -> mmap.mmap | None:
        if self._closed:
            raise ValueError("Token cache reader is closed")
        shard = self._shards[shard_index]
        if not shard.lengths:
            return None
        if shard_index in self._open:
            self._open.move_to_end(shard_index)
            return self._open[shard_index][1]
        stream = shard.token_path.open("rb")
        try:
            mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            stream.close()
            raise
        self._open[shard_index] = stream, mapping
        if len(self._open) > self.max_open_shards:
            _, (old_stream, old_mapping) = self._open.popitem(last=False)
            old_mapping.close()
            old_stream.close()
        return mapping

    def get_document(self, shard_index: int, row_group_index: int, row_index: int) -> list[int]:
        """Return BOS-prefixed Token IDs for one row inside a Parquet row group."""
        if not 0 <= shard_index < len(self._shards):
            raise IndexError(f"shard {shard_index} outside Token cache")
        shard = self._shards[shard_index]
        if not 0 <= row_group_index < len(shard.row_group_lengths):
            raise IndexError(f"row group {row_group_index} outside shard {shard_index}")
        group_length = shard.row_group_lengths[row_group_index]
        if not 0 <= row_index < group_length:
            raise IndexError(f"row {row_index} outside row group {row_group_index}")
        physical_row = shard.row_group_starts[row_group_index] + row_index
        mapping = self._mapping(shard_index)
        if mapping is None:
            raise ValueError("A nonempty row group has no Token cache bytes")
        return self._decode(shard, mapping, physical_row)

    @staticmethod
    def _decode(shard: _Shard, mapping: mmap.mmap, physical_row: int) -> list[int]:
        start = 4 * shard.offsets[physical_row]
        end = start + 4 * shard.lengths[physical_row]
        tokens = array("I")
        tokens.frombytes(mapping[start:end])
        if sys.byteorder != "little":
            tokens.byteswap()
        return tokens.tolist()

    def read_row_group(self, shard_index: int, row_group_index: int) -> list[list[int]]:
        """Return cached documents in the same order as ``read_row_group``."""
        if not 0 <= shard_index < len(self._shards):
            raise IndexError(f"shard {shard_index} outside Token cache")
        shard = self._shards[shard_index]
        if not 0 <= row_group_index < len(shard.row_group_lengths):
            raise IndexError(f"row group {row_group_index} outside shard {shard_index}")
        count = shard.row_group_lengths[row_group_index]
        if count == 0:
            return []
        mapping = self._mapping(shard_index)
        if mapping is None:
            raise ValueError("A nonempty row group has no Token cache bytes")
        start = shard.row_group_starts[row_group_index]
        return [self._decode(shard, mapping, start + row) for row in range(count)]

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
        if not 0 <= shard_index < len(self._shards):
            raise IndexError(f"shard {shard_index} outside Token cache")
        shard = self._shards[shard_index]
        if not 0 <= group_index < len(shard.row_group_lengths):
            raise IndexError(f"row group {group_index} outside shard {shard_index}")
        if not 0 <= row_index < shard.row_group_lengths[group_index]:
            raise IndexError(f"row {row_index} outside row group {group_index}")
        physical_row = shard.row_group_starts[group_index] + row_index
        with shard.index_path.open("rb") as stream:
            stream.seek(shard.index_line_offsets[physical_row])
            row = json.loads(stream.readline().decode("utf-8"))
        return {name: row[name] for name in ("sample_id", "source_id", "domain")}

    def close(self) -> None:
        for stream, mapping in self._open.values():
            mapping.close()
            stream.close()
        self._open.clear()
        self._closed = True

    def __enter__(self) -> "TokenCacheReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
