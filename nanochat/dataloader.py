"""
Distributed dataloaders for pretraining.

Each row starts with the oldest buffered document, then packs complete
documents by best fit. Long documents continue on later rows. Evaluation
stops after a single pass, padding the final batch as needed.
"""

import hashlib
import json
import logging
import numbers
import os
import random
import sys
import sqlite3
import tempfile
import time
from collections import OrderedDict, defaultdict
from contextlib import ExitStack
from functools import lru_cache, wraps
from pathlib import Path

import torch
import torch.distributed as dist
import pyarrow.parquet as pq
from data.parquet.quality import (
    listed_shards, normalized_hash, remaining_cross_split_count, sha256_file as _sha256_file,
    verify_quality_report,
)

from nanochat.common import get_dist_info
from nanochat.dataset import _dataset_directories, get_parquet_paths

_STATE_VERSION = 2
_SHUFFLE_ALGORITHM = "hierarchical_v1"
_PACKING_ALGORITHM = "fifo_bestfit_v1"
_FAIR_PACKING = "round_robin_v1"
_LEGACY_PACKING_ALGORITHM = "cropping_bestfit_v1"
_PARQUET_STAT_SETTLE_NS = 1_000_000_000
DEFAULT_DATA_SHUFFLE_SEED = 42
_TRAIN_DATA_IDENTITY_FIELDS = (
    "dataset_signature",
    "manifest_signature",
    "shuffle_seed",
    "shuffle_algorithm",
    "packing_algorithm",
    "context_overlap",
    "long_doc_fraction",
    "batch_size",
    "sequence_length",
    "buffer_size",
    "row_group_cache_bytes",
    "bos_token",
    "independent_documents",
    "bad_sample_policy",
    "max_document_chars",
    "max_document_tokens",
    "track_packed_refs",
    "reject_cross_split_duplicates",
)
logger = logging.getLogger(__name__)


def raise_if_distributed_loader_error(local_error, context):
    """Report a loader failure on every rank before the next training collective."""
    if dist.is_available() and dist.is_initialized():
        # A scalar reduction is cheap on the hot path. Exchange Python error
        # strings only when at least one rank actually failed.
        flag_device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl" else torch.device("cpu")
        )
        failed = torch.tensor(int(bool(local_error)), dtype=torch.int32, device=flag_device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if not failed.item():
            return
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_error)
    else:
        gathered = [local_error]
    if any(gathered):
        details = [f"rank {rank}: {error}" for rank, error in enumerate(gathered) if error]
        raise RuntimeError(f"{context}: {'; '.join(details)}")


def _training_row_groups(parquet_paths):
    """Build a stable, metadata-only manifest of nonempty training row groups."""
    groups = []
    for pq_idx, filepath in enumerate(parquet_paths):
        with pq.ParquetFile(filepath) as pf:
            for rg_idx in range(pf.num_row_groups):
                row_count = pf.metadata.row_group(rg_idx).num_rows
                if row_count:
                    groups.append((pq_idx, rg_idx, row_count))
    return groups


def _manifest_signature(groups):
    return hashlib.sha256(json.dumps(groups, separators=(",", ":")).encode()).hexdigest()


def assert_distributed_train_loader_consistent(state):
    """Check rank-invariant training data settings after every rank has joined the collective."""
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("Training data consistency check requires an initialized process group.")

    config = state.get("config") if isinstance(state, dict) else None
    config = config if isinstance(config, dict) else {}
    local = {field: config[field] for field in _TRAIN_DATA_IDENTITY_FIELDS if field in config}
    local.setdefault("row_group_cache_bytes", 0)
    local.setdefault("context_overlap", 0)
    local.setdefault("long_doc_fraction", None)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)

    for field in _TRAIN_DATA_IDENTITY_FIELDS:
        missing = [rank for rank, peer in enumerate(gathered) if field not in peer]
        if missing:
            ranks = ", ".join(f"rank {rank}" for rank in missing)
            raise ValueError(f"Training ranks are missing {field}: {ranks}.")

    for field in _TRAIN_DATA_IDENTITY_FIELDS:
        values = [peer[field] for peer in gathered]
        if field == "shuffle_seed":
            invalid = [rank for rank, value in enumerate(values) if type(value) is not int]
        elif field in {"dataset_signature", "manifest_signature", "shuffle_algorithm", "packing_algorithm"}:
            invalid = [rank for rank, value in enumerate(values) if not isinstance(value, str) or not value]
        else:
            invalid = []
        if invalid:
            details = ", ".join(f"rank {rank}={values[rank]!r}" for rank in invalid)
            raise ValueError(f"Training ranks have invalid {field}: {details}.")

    for field in _TRAIN_DATA_IDENTITY_FIELDS:
        values = [peer[field] for peer in gathered]
        if any(value != values[0] for value in values[1:]):
            details = ", ".join(f"rank {rank}={value!r}" for rank, value in enumerate(values))
            raise ValueError(f"Training ranks disagree on {field}: {details}.")


def _shuffle_seed(seed, epoch, *parts):
    """Derive independent, stable seeds without advancing the model's RNG."""
    payload = json.dumps([_SHUFFLE_ALGORITHM, seed, epoch, *parts], separators=(",", ":"))
    return int.from_bytes(hashlib.blake2b(payload.encode(), digest_size=16).digest(), "big")


class _ParquetFileCache:
    """Reuse a bounded number of Parquet handles when group order crosses files."""

    def __init__(self, paths, max_open=8):
        self.paths = paths
        self.max_open = max_open
        self.open_files = OrderedDict()

    def get(self, pq_idx):
        pf = self.open_files.pop(pq_idx, None)
        if pf is None:
            pf = pq.ParquetFile(self.paths[pq_idx])
        self.open_files[pq_idx] = pf
        if len(self.open_files) > self.max_open:
            _, old_file = self.open_files.popitem(last=False)
            old_file.close()
        return pf

    def close(self):
        for pf in self.open_files.values():
            pf.close()
        self.open_files.clear()


class DatasetChangedError(ValueError):
    """A shard changed after its identity was established for this loader."""


class _RowGroupProvenanceCache:
    """Keep only audit columns, with a bound on retained Arrow buffers."""

    def __init__(self, paths, max_bytes=16 * 1024 * 1024, max_groups=8):
        if type(max_bytes) is not int or max_bytes < 0 or type(max_groups) is not int or max_groups < 1:
            raise ValueError("Provenance cache needs nonnegative bytes and positive group capacity")
        self.paths = paths
        self.identities = [_shard_stat(path) for path in paths]
        self.max_bytes = max_bytes
        self.max_groups = max_groups
        self.entries = OrderedDict()
        self.current_bytes = 0

    def _check_file(self, index):
        if _shard_stat(self.paths[index]) != self.identities[index]:
            raise DatasetChangedError(f"Parquet shard changed during provenance reading: {self.paths[index]}")

    def get(self, index, group, row):
        self._check_file(index)
        key = index, group
        if key in self.entries:
            self.entries.move_to_end(key)
            entry, _ = self.entries[key]
        else:
            with pq.ParquetFile(self.paths[index]) as parquet:
                columns = [c for c in ("sample_id", "source_id", "domain")
                           if c in parquet.schema_arrow.names]
                entry = parquet.read_row_group(group, columns=columns) if columns else None
            self._check_file(index)
            size = entry.get_total_buffer_size() if entry is not None else 0
            if size <= self.max_bytes:
                while self.entries and (len(self.entries) >= self.max_groups
                                        or self.current_bytes + size > self.max_bytes):
                    _, (_, removed) = self.entries.popitem(last=False)
                    self.current_bytes -= removed
                self.entries[key] = entry, size
                self.current_bytes += size
        if entry is None:
            return {}
        return {name: entry.column(i)[row].as_py() for i, name in enumerate(entry.schema.names)}

    def close(self):
        self.entries.clear()
        self.current_bytes = 0


def _managed_loader(function):
    @wraps(function)
    def managed(*args, **kwargs):
        with ExitStack() as resources:
            kwargs["_resources"] = resources
            yield from function(*args, **kwargs)
    return managed


class _RowGroupTextCache:
    """Optional decoded-text LRU with an approximate Python-memory byte bound."""

    def __init__(self, parquet_paths, max_bytes):
        self.paths = parquet_paths
        self.stats_at_open = [_shard_stat(path) for path in parquet_paths]
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.oversized = 0

    def _check(self, index):
        try:
            if _shard_stat(self.paths[index]) == self.stats_at_open[index]:
                return
        except OSError as error:
            raise DatasetChangedError(f"Cannot stat cached shard: {self.paths[index]}") from error
        raise DatasetChangedError(f"Parquet shard changed during cached reading: {self.paths[index]}")

    def get(self, pq_idx, rg_idx, parquet_file):
        self._check(pq_idx)
        key = (pq_idx, rg_idx)
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.entries[key] = entry
            self.hits += 1
            return entry[0]

        self.misses += 1
        texts = parquet_file.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
        self._check(pq_idx)
        size_bytes = sys.getsizeof(texts) + sum(sys.getsizeof(text) for text in texts)
        if size_bytes > self.max_bytes:
            self.oversized += 1
            return texts
        while self.current_bytes + size_bytes > self.max_bytes:
            _, (_, evicted_bytes) = self.entries.popitem(last=False)
            self.current_bytes -= evicted_bytes
            self.evictions += 1
        self.entries[key] = (texts, size_bytes)
        self.current_bytes += size_bytes
        return texts

    def stats(self):
        return {
            "hits": self.hits, "misses": self.misses,
            "evictions": self.evictions, "oversized": self.oversized,
            "entries": len(self.entries), "bytes": self.current_bytes,
            "capacity_bytes": self.max_bytes,
        }


def _rank_group_positions(start, stop, rank, world_size):
    """Assign global positions in either sequential or shuffled order without copying indices."""
    return range(start + (rank - start) % world_size, stop, world_size)


def _read_group(pq_idx, rg_idx, pf, row_group_cache):
    if row_group_cache is not None:
        return row_group_cache.get(pq_idx, rg_idx, pf)
    return pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()


def _shuffled_document_batches(parquet_paths, groups, resume_cursor, tokenizer_batch_size,
                               shuffle_seed, rank, world_size, row_group_cache=None, bad_sample_policy="error"):
    """Yield shuffled training documents with physical refs and a logical next-read cursor."""
    if len(groups) < world_size:
        raise ValueError(
            f"The train split has {len(groups)} nonempty Parquet row groups for {world_size} ranks. "
            "Provide at least one nonempty row group per rank or use fewer ranks."
        )
    if resume_cursor is None:
        resume_cursor = {"epoch": 1, "group_pos": rank, "row_pos": 0}
    if not isinstance(resume_cursor, dict) or not all(
        key in resume_cursor for key in ("epoch", "group_pos", "row_pos")
    ):
        raise ValueError("Invalid shuffled dataloader cursor.")
    epoch = resume_cursor["epoch"]
    start_group_pos = resume_cursor["group_pos"]
    start_row_pos = resume_cursor["row_pos"]
    if (
        not all(isinstance(value, int) and not isinstance(value, bool)
                for value in (epoch, start_group_pos, start_row_pos))
        or epoch < 1 or not rank <= start_group_pos < len(groups)
        or start_group_pos % world_size != rank or start_row_pos < 0
    ):
        raise ValueError("Invalid shuffled dataloader cursor position for this rank.")

    file_cache = _ParquetFileCache(parquet_paths)
    try:
        while True:
            group_order = list(range(len(groups)))
            random.Random(_shuffle_seed(shuffle_seed, epoch, "groups")).shuffle(group_order)
            for group_pos in _rank_group_positions(start_group_pos, len(groups), rank, world_size):
                pq_idx, rg_idx, row_count = groups[group_order[group_pos]]
                row_pos = start_row_pos if group_pos == start_group_pos else 0
                if row_pos >= row_count:
                    raise ValueError("Shuffled dataloader cursor is past its row group.")
                row_order = list(range(row_count))
                random.Random(_shuffle_seed(shuffle_seed, epoch, "rows", pq_idx, rg_idx)).shuffle(row_order)
                try:
                    pf = file_cache.get(pq_idx)
                    texts = _read_group(pq_idx, rg_idx, pf, row_group_cache)
                except Exception as error:
                    if (isinstance(error, DatasetChangedError)
                            or bad_sample_policy == "error"):
                        raise ValueError(
                            f"Cannot read Parquet row group {parquet_paths[pq_idx]}#{rg_idx} "
                            f"at epoch {epoch}: {error}"
                        ) from error
                    next_group_pos = group_pos + world_size
                    next_cursor = (
                        {"epoch": epoch, "group_pos": next_group_pos, "row_pos": 0}
                        if next_group_pos < len(groups)
                        else {"epoch": epoch + 1, "group_pos": rank, "row_pos": 0}
                    )
                    yield [], {
                        "pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch,
                        "refs": [], "cursor": next_cursor,
                        "read_refs": [
                            (epoch, pq_idx, rg_idx, row_idx)
                            for row_idx in row_order[row_pos:]
                        ],
                        "rejection": {
                            "reason": "row_group_read_error", "error": str(error)[:300],
                            "count": row_count - row_pos,
                        },
                    }
                    continue
                if len(texts) != row_count:
                    raise DatasetChangedError(
                        f"Training row group {parquet_paths[pq_idx]}#{rg_idx} "
                        "changed after its manifest was built."
                    )
                for i in range(row_pos, row_count, tokenizer_batch_size):
                    selected_rows = row_order[i:i + tokenizer_batch_size]
                    next_row_pos = i + len(selected_rows)
                    if next_row_pos < row_count:
                        next_cursor = {"epoch": epoch, "group_pos": group_pos, "row_pos": next_row_pos}
                    else:
                        next_group_pos = group_pos + world_size
                        next_cursor = (
                            {"epoch": epoch, "group_pos": next_group_pos, "row_pos": 0}
                            if next_group_pos < len(groups)
                            else {"epoch": epoch + 1, "group_pos": rank, "row_pos": 0}
                        )
                    yield [texts[row_idx] for row_idx in selected_rows], {
                        "pq_idx": pq_idx,
                        "rg_idx": rg_idx,
                        "epoch": epoch,
                        "refs": [(epoch, pq_idx, rg_idx, row_idx) for row_idx in selected_rows],
                        "cursor": next_cursor,
                    }
            epoch += 1
            start_group_pos = rank
            start_row_pos = 0
    finally:
        file_cache.close()


def _mixed_windows(source, start, seed, batch_size, capacity, active_groups, byte_limit):
    """Replay a bounded rank-local window from its first raw cursor on resume."""
    start = start.copy()
    offset = start.pop("window_offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid shuffle window offset.")
    pending = None
    while True:
        items = []
        payload = 0
        groups_seen = set()
        end = start
        while len(items) < capacity and payload < byte_limit:
            docs, info = pending if pending is not None else next(source)
            pending = None
            if "rejection" in info:
                if items:
                    pending = (docs, info)
                    break
                if offset:
                    raise ValueError("Cannot reconstruct interrupted shuffle window.")
                yield docs, info
                start = end = info["cursor"]
                continue
            # Conservative payload estimate for Unicode and Python integer token lists.
            size = sum(64 + (4 * len(x) if isinstance(x, str) else
                             40 * len(x) if isinstance(x, (list, tuple)) else 0) for x in docs)
            if items and (len(items) + len(docs) > capacity or payload + size > byte_limit):
                pending = (docs, info)
                break
            groups_seen.add((info["pq_idx"], info["rg_idx"]))
            items.extend(zip(docs, info["refs"]))
            payload += size
            end = info["cursor"]
            if end["epoch"] != start["epoch"] or (len(groups_seen) >= active_groups and end["row_pos"] == 0):
                break
        if offset >= len(items):
            raise ValueError("Shuffle window offset exceeds reconstructed window.")
        rng = random.Random(_shuffle_seed(seed, start["epoch"], "window",
                                          start["group_pos"], start["row_pos"]))
        rng.shuffle(items)
        for i in range(offset, len(items), batch_size):
            chunk = items[i:i + batch_size]
            refs = [ref for _, ref in chunk]
            epoch, pq_idx, rg_idx, _ = refs[0]
            consumed = i + len(chunk)
            cursor = end if consumed == len(items) else dict(start, window_offset=consumed)
            yield [doc for doc, _ in chunk], {
                "epoch": epoch, "pq_idx": pq_idx, "rg_idx": rg_idx,
                "refs": refs, "cursor": cursor,
            }
        start, offset = end, 0


def _document_batches(
    split, resume_state_dict, tokenizer_batch_size, data_dir=None, *,
    parquet_paths=None, include_row_offset=False, shuffle_seed=None, row_groups=None,
    row_group_cache=None, bad_sample_policy="error",
    allow_empty_rank=False, finite=False, shuffle_buffer_size=0, shuffle_active_groups=4,
    shuffle_buffer_bytes=256 * 1024**2,
):
    """
    Iterate over document batches (list of text strings) from Parquet files.

    Sequential splits yield a text batch and its physical position.
    Shuffled training yields a batch and its physical refs plus logical next-read cursor.
    """
    _, ddp_rank, _, ddp_world_size = get_dist_info()

    if parquet_paths is None:
        parquet_paths = get_parquet_paths(split, data_dir)

    if split == "train" and shuffle_seed is not None:
        if row_groups is None:
            row_groups = _training_row_groups(parquet_paths)
        start = resume_state_dict if resume_state_dict is not None else dict(epoch=1, group_pos=ddp_rank, row_pos=0)
        raw_size = min(tokenizer_batch_size, shuffle_buffer_size or tokenizer_batch_size)
        source = _shuffled_document_batches(
            parquet_paths, row_groups, start, raw_size,
            shuffle_seed, ddp_rank, ddp_world_size, row_group_cache, bad_sample_policy,
        )
        if not shuffle_buffer_size:
            yield from source
            return
        try:
            yield from _mixed_windows(source, start, shuffle_seed, tokenizer_batch_size,
                                      shuffle_buffer_size, shuffle_active_groups, shuffle_buffer_bytes)
        finally:
            source.close()
        return

    epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1

    while True:
        groups_seen = 0
        resume_group = 0
        yielded = False
        for pq_idx, filepath in enumerate(parquet_paths):
            with pq.ParquetFile(filepath) as pf:
                shard_offset = groups_seen
                groups_seen += pf.num_row_groups
                if resume_state_dict is not None:
                    if pq_idx < resume_state_dict["pq_idx"]:
                        continue
                    if pq_idx == resume_state_dict["pq_idx"] and resume_state_dict["rg_idx"] is not None:
                        last_group = shard_offset + resume_state_dict["rg_idx"]
                        if "row_offset" in resume_state_dict:
                            resume_group = last_group
                        else:
                            # Older checkpoints store the last group read by rank 0.
                            resume_group = (last_group // ddp_world_size + 1) * ddp_world_size
                # Continue round-robin rank assignment across shard boundaries.
                start = max(shard_offset, resume_group)
                for group_pos in _rank_group_positions(start, groups_seen, ddp_rank, ddp_world_size):
                    rg_idx = group_pos - shard_offset
                    row_offset = 0
                    if resume_state_dict is not None and (pq_idx, rg_idx) == (
                        resume_state_dict["pq_idx"], resume_state_dict["rg_idx"]
                    ):
                        row_offset = resume_state_dict.get("row_offset", 0)
                        if row_offset == pf.metadata.row_group(rg_idx).num_rows:
                            continue
                    try:
                        batch = _read_group(pq_idx, rg_idx, pf, row_group_cache)
                    except Exception as error:
                        if (isinstance(error, DatasetChangedError)
                                or bad_sample_policy == "error"):
                            raise ValueError(
                                f"Cannot read Parquet row group {filepath}#{rg_idx} "
                                f"at epoch {epoch}: {error}"
                            ) from error
                        row_count = pf.metadata.row_group(rg_idx).num_rows
                        yield [], {
                            "pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch,
                            "refs": [],
                            "read_refs": [
                                (epoch, pq_idx, rg_idx, row_idx)
                                for row_idx in range(row_offset, row_count)
                            ],
                            "cursor": {"pq_idx": pq_idx, "rg_idx": rg_idx,
                                       "epoch": epoch, "row_offset": row_count},
                            "rejection": {
                                "reason": "row_group_read_error", "error": str(error)[:300],
                                "count": row_count - row_offset,
                            },
                        }
                        yielded = True
                        continue
                    for i in range(row_offset, len(batch), tokenizer_batch_size):
                        yielded = True
                        position = (pq_idx, rg_idx, epoch)
                        if include_row_offset:
                            position += (i,)
                        yield batch[i:i+tokenizer_batch_size], position
        # A partial resumed epoch may be empty. A full epoch must supply data.
        if not yielded and resume_state_dict is None and allow_empty_rank:
            yield [], {
                "pq_idx": 0, "rg_idx": 0, "epoch": epoch, "refs": [],
                "cursor": None, "empty_rank": True,
            }
        elif not yielded and resume_state_dict is None:
            raise ValueError(
                f"The '{split}' split produced no rows for rank {ddp_rank} of {ddp_world_size}. "
                "Check the dataset and use fewer ranks or create more nonempty Parquet row groups."
            )
        if finite:
            return
        resume_state_dict = None
        epoch += 1


def _dataset_signature(parquet_paths):
    # Legacy metadata-only identity. Manifest-backed data adds verified bytes below.
    shards = []
    for path in parquet_paths:
        info = os.stat(path)
        shards.append((os.path.abspath(path), info.st_size, info.st_mtime_ns))
    return hashlib.sha256(json.dumps(shards).encode()).hexdigest()


def _shard_stat(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=32768)
def _manifest_shard_sha256(path, identity):
    """Reuse a byte check while the same file version remains in this process."""
    digest = _sha256_file(path)
    if _shard_stat(path) != identity:
        raise DatasetChangedError(f"Dataset shard changed during SHA256 verification: {path}")
    return digest


def verified_parquet_sha256(path):
    """Hash a shard and validate its identity at the start and end of the check."""
    path = Path(path).resolve()
    identity = _shard_stat(path)
    # Windows ctime can be creation time. On other filesystems, two writes
    # in the same timestamp tick can leave the identity of a fresh shard unchanged.
    stable = os.name != "nt" and time.time_ns() - identity[-1] >= _PARQUET_STAT_SETTLE_NS
    digest = (_manifest_shard_sha256(path, identity) if stable else _sha256_file(path))
    if _shard_stat(path) != identity:
        raise DatasetChangedError(f"Dataset shard changed during SHA256 verification: {path}")
    return digest


@lru_cache(maxsize=2)
def _verify_combined_split_isolation(shards):
    """Index held-out splits only. Stream train last, regardless of caller order."""
    with tempfile.TemporaryDirectory(prefix="nanochat-split-union-") as temporary:
        connection = sqlite3.connect(Path(temporary) / "texts.sqlite3")
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("CREATE TABLE seen (hash TEXT PRIMARY KEY, split TEXT) WITHOUT ROWID")
            with connection:
                for split, path, identity in sorted(shards, key=lambda row: row[0] == "train"):
                    if _shard_stat(path) != identity:
                        raise ValueError(f"Dataset shard changed during combined split audit: {path}")
                    with pq.ParquetFile(path) as parquet:
                        for batch in parquet.iter_batches(batch_size=4096, columns=["text"]):
                            for text in batch.column(0).to_pylist():
                                if not isinstance(text, str) or not text.strip():
                                    continue
                                fingerprint = normalized_hash(text)
                                previous = connection.execute(
                                    "SELECT split FROM seen WHERE hash = ?", (fingerprint,)
                                ).fetchone()
                                if previous and previous[0] != split:
                                    raise ValueError(
                                        f"Combined dataset has an exact duplicate across splits "
                                        f"({previous[0]} and {split}): {path}"
                                    )
                                if not previous and split != "train":
                                    connection.execute("INSERT INTO seen VALUES (?, ?)", (fingerprint, split))
            for _, path, identity in shards:
                if _shard_stat(path) != identity:
                    raise ValueError(f"Dataset shard changed during combined split audit: {path}")
        finally:
            connection.close()


def _verified_dataset_manifests(parquet_paths, data_dir, *,
                                reject_cross_split_duplicates=False):
    """Verify manifest-backed corpus bytes once at stateful loader startup.

    In strict mode, scan all splits if a verified duplicate report is unavailable.
    A manifest and its shards are not an authenticity guarantee against an actor
    able to rewrite both, but bind resume to the exact converted corpus version.
    """
    if data_dir is None:
        data_dir = os.environ.get("NANOCHAT_DATASET_DIR")
    if isinstance(data_dir, (str, os.PathLike)):
        data_dir = [data_dir]
    if not data_dir:
        return [], {}

    need_scan = len(data_dir) > 1
    selected_paths = {Path(path).resolve() for path in parquet_paths}
    identities = []
    verified_hashes = {}
    for dataset_path in data_dir:
        directory = Path(dataset_path).expanduser().resolve()
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            need_scan = True
            continue
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest.get("schema_version") != 2:
            raise ValueError(f"Unsupported dataset manifest schema in {manifest_path}.")
        report = manifest.get("quality_report", {})
        exact = report.get("exact_duplicates", {})
        cross_split = remaining_cross_split_count(exact)
        if "cross_split" not in exact or "audit_integrity" not in manifest:
            need_scan = True
        elif reject_cross_split_duplicates:
            verify_quality_report(directory, manifest)
        if cross_split:
            message = (
                f"Dataset manifest reports {cross_split} exact duplicates across splits: "
                f"{manifest_path}"
            )
            if reject_cross_split_duplicates:
                raise ValueError(message)
            logger.warning("%s", message)
        splits = manifest.get("splits")
        expected = manifest.get("shard_integrity")
        if not isinstance(splits, dict) or not isinstance(expected, dict):
            raise ValueError(f"Dataset manifest lacks splits or shard_integrity: {manifest_path}")
        listed = listed_shards(splits)
        if set(expected) != listed:
            raise ValueError(f"Dataset manifest shard index differs from its split lists: {manifest_path}")
        actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*.parquet")}
        if actual != listed:
            raise ValueError(f"Parquet files differ from dataset manifest: {manifest_path}")
        for selected in selected_paths:
            if selected.is_relative_to(directory) and selected.relative_to(directory).as_posix() not in listed:
                raise ValueError(f"Selected Parquet shard is absent from dataset manifest: {selected}")
        for relative, metadata in expected.items():
            candidate = (directory / relative).resolve()
            if not candidate.is_relative_to(directory) or candidate.suffix != ".parquet":
                raise ValueError(f"Invalid dataset manifest shard path: {relative}")
            shard_identity = _shard_stat(candidate)
            if shard_identity[2] != metadata["size_bytes"]:
                raise ValueError(f"Dataset manifest shard size mismatch: {candidate}")
            actual_sha256 = verified_parquet_sha256(candidate)
            if _shard_stat(candidate) != shard_identity:
                raise DatasetChangedError(f"Dataset shard changed during manifest verification: {candidate}")
            if actual_sha256 != metadata["sha256"]:
                raise ValueError(f"Dataset manifest shard SHA256 mismatch: {candidate}")
            verified_hashes[candidate] = actual_sha256
        identities.append({
            "directory": str(directory),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "normalization_version": manifest.get("normalization_version"),
            "cleaning_fingerprint": manifest.get("cleaning_fingerprint"),
            "source_fingerprint": manifest.get("source_fingerprint"),
        })
    if reject_cross_split_duplicates and need_scan:
        directories = list(_dataset_directories(data_dir))
        union = tuple(
            (split, str(Path(path).resolve()), _shard_stat(path))
            for split in ("val", "test", "train")
            for directory in directories
            if split != "test" or (directory / split).is_dir()
            for path in get_parquet_paths(split, directory)
        )
        _verify_combined_split_isolation(union)

    return identities, verified_hashes


def _restore_buffer_texts(parquet_paths, doc_refs):
    """Read each referenced row group once and preserve the best-fit buffer order."""
    positions_by_group = defaultdict(list)
    for position, ref in enumerate(doc_refs):
        if len(ref) != 4:
            raise ValueError("Invalid shuffled dataloader buffer reference.")
        _, pq_idx, rg_idx, row_idx = ref
        positions_by_group[pq_idx, rg_idx].append((position, row_idx))
    texts = [None] * len(doc_refs)
    for (pq_idx, rg_idx), positions in positions_by_group.items():
        with pq.ParquetFile(parquet_paths[pq_idx]) as pf:
            rows = pf.read_row_group(rg_idx, columns=["text"]).column("text")
            for position, row_idx in positions:
                texts[position] = rows[row_idx].as_py()
    return texts


@_managed_loader
def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, data_dir=None, *, shuffle_seed=DEFAULT_DATA_SHUFFLE_SEED,
    shuffle_buffer_size=0, shuffle_active_groups=4, shuffle_buffer_bytes=256 * 1024**2,
    independent_documents=False, row_group_cache_bytes=0, bad_sample_policy="error",
    max_document_chars=None, max_document_tokens=None, track_packed_refs=False,
    reject_cross_split_duplicates=False,
    allow_empty_eval_rank=False,
    fair_packing=None,
    context_overlap=None, long_doc_fraction=None,
    fim_rate=0.0,
    finite=None,
    _track_state=True,
    _resources=None,
):
    """
    BOS-aligned packing with oldest-first row starts by default.

    Optional length buckets steer row starts by fresh body-token share. Fair
    packing rotates tails and takes the oldest fitting filler. Continuations
    replay up to context_overlap prior tokens as input only. Saved offsets
    always identify the first unseen token, even for overlapping windows.

    The state yielded with a batch replays that batch on resume. This lets the
    trainer save its prefetched, unconsumed batch without copying tokens off the device.
    With independent_documents=True, yield a fourth B x T document_ids tensor.
    The IDs identify the document containing each input position; targets whose
    shifted token belongs to the next document are set to -1.

    Device tensors are views into a reused buffer. Finish consuming a batch
    before requesting the next one, and clone tensors that must be retained.
    Callers using another CUDA stream must synchronize it before advancing.
    """
    fim = None
    if fim_rate:
        if split != "train" or not 0 < fim_rate <= 1 or not _track_state:
            raise ValueError("FIM requires tracked training data and a rate in (0, 1]")
        from nanochat.training_routes.fim import FillMiddle
        fim = FillMiddle(tokenizer, T, fim_rate)

    def prepare_document(tokens, ref):
        if fim is None:
            return tokens
        return fim.pretrain(tokens, random.Random(_shuffle_seed(shuffle_seed, "fim", ref)))

    if type(B) is not int or B < 1 or type(T) is not int or T < 1:
        raise ValueError("Batch size and sequence length must be positive integers.")
    if tokenizer_batch_size <= 0 or buffer_size <= 0:
        raise ValueError("tokenizer_batch_size and buffer_size must be positive.")
    if type(allow_empty_eval_rank) is not bool:
        raise ValueError("allow_empty_eval_rank must be a boolean.")
    if finite is None:
        finite = (resume_state_dict.get("config", {}).get("finite", False)
                  if resume_state_dict is not None else split != "train")
    if type(finite) is not bool:
        raise ValueError("finite must be a boolean.")
    if bad_sample_policy not in ("error", "skip"):
        raise ValueError("bad_sample_policy must be 'error' or 'skip'.")
    for name, limit in (("max_document_chars", max_document_chars),
                        ("max_document_tokens", max_document_tokens)):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"{name} must be a positive integer or None.")
    if type(row_group_cache_bytes) is not int or row_group_cache_bytes < 0:
        raise ValueError("row_group_cache_bytes must be a nonnegative integer.")
    row_capacity = T + 1
    parquet_paths = get_parquet_paths(split, data_dir)
    bos_token = tokenizer.get_bos_token_id()
    get_vocab_size = getattr(tokenizer, "get_vocab_size", None)
    vocab_size = get_vocab_size() if callable(get_vocab_size) else None
    shuffle_enabled = split == "train" and not finite
    if (type(shuffle_buffer_size) is not int or shuffle_buffer_size < 0
            or type(shuffle_active_groups) is not int or shuffle_active_groups < 1
            or type(shuffle_buffer_bytes) is not int or shuffle_buffer_bytes < 1):
        raise ValueError("Invalid shuffle window settings.")
    if shuffle_enabled and (not isinstance(shuffle_seed, int) or isinstance(shuffle_seed, bool)):
        raise ValueError("shuffle_seed must be an integer for the train split.")
    row_groups = _training_row_groups(parquet_paths) if shuffle_enabled else None
    exact_resume = resume_state_dict is not None and "version" in resume_state_dict
    if resume_state_dict is not None and not exact_resume:
        raise ValueError("Unsupported dataloader state without a version.")
    if exact_resume:
        packing_algorithm = resume_state_dict.get("config", {}).get(
            "packing_algorithm", _LEGACY_PACKING_ALGORITHM,
        )
        if fair_packing is not None and fair_packing != (packing_algorithm == _FAIR_PACKING):
            raise ValueError("fair_packing conflicts with checkpoint")
        if packing_algorithm not in (_PACKING_ALGORITHM, _FAIR_PACKING, _LEGACY_PACKING_ALGORITHM):
            raise ValueError(f"Unsupported dataloader packing algorithm: {packing_algorithm!r}.")
    else:
        packing_algorithm = _FAIR_PACKING if fair_packing else _PACKING_ALGORITHM
    fair = packing_algorithm == _FAIR_PACKING
    lossless = packing_algorithm != _LEGACY_PACKING_ALGORITHM
    saved = resume_state_dict["config"] if exact_resume else {}
    if context_overlap is None:
        context_overlap = saved.get("context_overlap", 0)
    if long_doc_fraction is None:
        long_doc_fraction = saved.get("long_doc_fraction")
    if type(context_overlap) is not int or not 0 <= context_overlap < T:
        raise ValueError("context_overlap must be an integer in [0, T)")
    if long_doc_fraction is not None and (
        type(long_doc_fraction) not in (int, float) or not 0 <= long_doc_fraction <= 1
    ):
        raise ValueError("long_doc_fraction must be between 0 and 1")
    if exact_resume and (context_overlap != saved.get("context_overlap", 0)
                         or long_doc_fraction != saved.get("long_doc_fraction")):
        raise ValueError("Length policy conflicts with checkpoint")
    if not lossless and (context_overlap or long_doc_fraction is not None):
        raise ValueError("Length policy requires lossless packing")
    length_mix = long_doc_fraction is not None
    balance, rows_seen = 0.0, 0
    if length_mix and exact_resume:
        balance, rows_seen = resume_state_dict["length_mix_state"]
        if (type(rows_seen) is not int or rows_seen < 0 or
                type(balance) not in (float, int) or not -T <= balance <= T):
            raise ValueError("Invalid length mix state")
    _, rank, _, world_size = get_dist_info()
    if (finite or reject_cross_split_duplicates) and not (_track_state or exact_resume):
        _, verified_hashes = _verified_dataset_manifests(
            parquet_paths, data_dir,
            reject_cross_split_duplicates=reject_cross_split_duplicates,
        )
    if _track_state or exact_resume:
        dataset_signature = _dataset_signature(parquet_paths)
        dataset_manifests, verified_hashes = _verified_dataset_manifests(
            parquet_paths, data_dir,
            reject_cross_split_duplicates=reject_cross_split_duplicates,
        )
        if dataset_manifests:
            dataset_signature = hashlib.sha256(json.dumps(
                [dataset_signature, dataset_manifests], sort_keys=True,
            ).encode()).hexdigest()
        legacy_paths = [
            Path(path).resolve() for path in parquet_paths
            if Path(path).resolve() not in verified_hashes
        ]
        if legacy_paths:
            shard_hashes = [(str(path), _sha256_file(path)) for path in legacy_paths]
            dataset_signature = hashlib.sha256(json.dumps(
                [dataset_signature, shard_hashes], sort_keys=True,
            ).encode()).hexdigest()
        config = {
            "rank": rank,
            "world_size": world_size,
            "split": split,
            "batch_size": B,
            "sequence_length": T,
            "buffer_size": buffer_size,
            "tokenizer_batch_size": tokenizer_batch_size,
            "bos_token": bos_token,
            "dataset_signature": dataset_signature,
            "manifest_signature": _manifest_signature(row_groups) if shuffle_enabled else None,
            "shuffle_seed": shuffle_seed if shuffle_enabled else None,
            "shuffle_algorithm": _SHUFFLE_ALGORITHM if shuffle_enabled else "sequential",
            "packing_algorithm": packing_algorithm,
            "finite": finite,
            "independent_documents": independent_documents,
            "bad_sample_policy": bad_sample_policy,
            "max_document_chars": max_document_chars,
            "max_document_tokens": max_document_tokens,
            "track_packed_refs": track_packed_refs,
            "reject_cross_split_duplicates": reject_cross_split_duplicates,
        }
        # Preserve fingerprints for runs created without a cache setting.
        if fim:
            config["fim_rate"] = fim_rate
        if context_overlap:
            config["context_overlap"] = context_overlap
        if length_mix:
            config["long_doc_fraction"] = long_doc_fraction
        if shuffle_enabled and shuffle_buffer_size:
            config.update(shuffle_algorithm=f"window_v1:{shuffle_buffer_size}:{shuffle_active_groups}:{shuffle_buffer_bytes}",
                          shuffle_buffer_size=shuffle_buffer_size, shuffle_active_groups=shuffle_active_groups,
                          shuffle_buffer_bytes=shuffle_buffer_bytes)
        if row_group_cache_bytes or (exact_resume and "row_group_cache_bytes" in resume_state_dict["config"]):
            config["row_group_cache_bytes"] = row_group_cache_bytes
        if dataset_manifests:
            config["dataset_manifests"] = dataset_manifests
        if legacy_paths:
            config["legacy_full_shard_sha256"] = True

    row_group_cache = _RowGroupTextCache(parquet_paths, row_group_cache_bytes) if row_group_cache_bytes else None
    cursor = {"epoch": 1, "group_pos": rank, "row_pos": 0} if shuffle_enabled else None
    doc_refs = []
    doc_buffer = []
    doc_offsets = []
    pq_idx, rg_idx, epoch = 0, 0, 1
    empty_rank = False
    bad_sample_stats = {"rejected_rows": 0, "by_reason": {}, "recent": []}
    epoch_progress = None
    if exact_resume:
        if resume_state_dict["version"] != _STATE_VERSION:
            raise ValueError(f"Unsupported dataloader state version {resume_state_dict['version']}.")
        saved_config = resume_state_dict["config"]
        # Retain historical metadata for run/audit identity only. Replay uses
        # the verified original Parquet shards and checkpoint tokenizer.
        legacy = ("token_cache_fingerprint", "token_cache_bindings")
        if any(saved_config.get(k) for k in legacy) and not (
            all(saved_config.get(k) for k in legacy) and config.get("dataset_manifests")
            and saved_config.get("dataset_manifests") == config["dataset_manifests"]
        ):
            raise ValueError("Cannot replay legacy offline Token IDs without bound source manifests.")
        config.update({k: saved_config[k] for k in legacy if k in saved_config})
        for key, value in config.items():
            # Older v2 checkpoints predate this opt-in mode and mean False.
            legacy_defaults = {
                "row_group_cache_bytes": 0,
                "independent_documents": False,
                "bad_sample_policy": "error", "max_document_chars": None,
                "max_document_tokens": None, "track_packed_refs": False,
                "reject_cross_split_duplicates": False,
                "legacy_full_shard_sha256": False,
                "packing_algorithm": _LEGACY_PACKING_ALGORITHM,
                "finite": False,
            }
            saved_value = saved_config.get(key, legacy_defaults.get(key))
            if saved_value != value:
                raise ValueError(
                    f"Dataloader resume mismatch for {key}: checkpoint has {saved_value!r}, current value is {value!r}."
                )
        cursor = resume_state_dict["cursor"]
        pq_idx = resume_state_dict.get("pq_idx", pq_idx)
        rg_idx = resume_state_dict.get("rg_idx", rg_idx)
        epoch = resume_state_dict.get("epoch", epoch)
        doc_refs = [tuple(ref) for ref in resume_state_dict["buffer"]]
        empty_rank = bool(resume_state_dict.get("empty_rank", False))
        epoch_progress = resume_state_dict.get("read_epoch_progress")
        if epoch_progress is not None:
            if (not isinstance(epoch_progress, dict)
                    or set(epoch_progress) != {"epoch", "accepted", "complete_from_start"}
                    or (epoch_progress["epoch"] is not None
                        and (type(epoch_progress["epoch"]) is not int or epoch_progress["epoch"] < 1))
                    or type(epoch_progress["accepted"]) is not int or epoch_progress["accepted"] < 0
                    or type(epoch_progress["complete_from_start"]) is not bool
                    or (epoch_progress["epoch"] is None and epoch_progress["accepted"] != 0)):
                raise ValueError("Invalid dataloader read epoch progress in the checkpoint.")
        if "bad_sample_stats" in resume_state_dict:
            bad_sample_stats = json.loads(json.dumps(resume_state_dict["bad_sample_stats"]))
        texts = _restore_buffer_texts(parquet_paths, doc_refs)
        for i in range(0, len(texts), tokenizer_batch_size):
            doc_buffer.extend(tokenizer.encode(
                texts[i:i+tokenizer_batch_size], prepend=bos_token, num_threads=tokenizer_threads,
            ))
        del texts
        if fim:
            doc_buffer = [prepare_document(doc, ref) for doc, ref in zip(doc_buffer, doc_refs)]
        if lossless:
            doc_offsets = resume_state_dict.get("buffer_offsets")
            if (not isinstance(doc_offsets, list) or len(doc_offsets) != len(doc_buffer)
                    or any(type(offset) is not int or not 1 <= offset <= max(1, len(doc) - 1)
                           for doc, offset in zip(doc_buffer, doc_offsets))):
                raise ValueError("Invalid lossless packing buffer offsets in the checkpoint.")
            doc_offsets = doc_offsets.copy()
    batches = _document_batches(
        split, cursor, tokenizer_batch_size, parquet_paths=parquet_paths, include_row_offset=True,
        shuffle_seed=shuffle_seed if shuffle_enabled else None, row_groups=row_groups,
        shuffle_buffer_size=shuffle_buffer_size, shuffle_active_groups=shuffle_active_groups,
        shuffle_buffer_bytes=shuffle_buffer_bytes,
        bad_sample_policy=bad_sample_policy,
        row_group_cache=row_group_cache,
        allow_empty_rank=(world_size > 1 and (finite or split != "train")
                          and (not _track_state or allow_empty_eval_rank)),
        finite=finite,
    )
    _resources.callback(batches.close)

    def reject_sample(ref, reason, error=None, *, count=1):
        source_epoch, source_pq, source_rg, source_row = ref
        record = {
            "epoch": source_epoch, "file": parquet_paths[source_pq],
            "row_group": source_rg, "row": source_row,
            "reason": reason, "count": count,
        }
        if error is not None:
            record["error"] = str(error)[:300]
        message = (
            f"Rejected {count} row(s) at {record['file']} "
            f"row_group={source_rg} row={source_row} epoch={source_epoch}: {reason}"
        )
        if error is not None:
            message += f" ({record['error']})"
        if bad_sample_policy == "error":
            raise ValueError(message)
        bad_sample_stats["rejected_rows"] += count
        reasons = bad_sample_stats["by_reason"]
        reasons[reason] = reasons.get(reason, 0) + count
        bad_sample_stats["recent"] = (bad_sample_stats["recent"] + [record])[-32:]
        logger.warning("%s", message)

    def validate_tokens(tokens, ref):
        if not isinstance(tokens, (list, tuple)) or not tokens:
            reject_sample(ref, "invalid_token_sequence", "Tokenizer returned no tokens")
            return False
        if tokens[0] != bos_token:
            reject_sample(ref, "invalid_token_sequence", "Tokenizer omitted the requested BOS")
            return False
        if max_document_tokens is not None and len(tokens) > max_document_tokens:
            reject_sample(ref, "overlong_tokens", f"{len(tokens)} > {max_document_tokens}")
            return False
        for token in tokens:
            # Native tokenizer IDs are plain ints. Retain the full integral
            # contract for external tokenizers, including rejection of bool.
            if ((type(token) is not int and (isinstance(token, bool) or not isinstance(token, numbers.Integral)))
                    or token < 0 or (vocab_size is not None and token >= vocab_size)):
                reject_sample(ref, "invalid_token_sequence", "Token ID is outside the tokenizer vocabulary")
                return False
        return True

    def encode_one(text_value, ref):
        try:
            result = tokenizer.encode([text_value], prepend=bos_token, num_threads=tokenizer_threads)
            if len(result) != 1:
                raise ValueError("Tokenizer returned a different number of documents")
        except Exception as error:
            reject_sample(ref, "tokenizer_exception", error)
            return None
        return result[0] if validate_tokens(result[0], ref) else None

    # Legacy v2 states lack the accepted count for their partial first epoch.
    # Keep their previous resume behavior until the next complete read epoch.
    read_epoch = epoch_progress["epoch"] if epoch_progress is not None else None
    accepted_in_epoch = epoch_progress["accepted"] if epoch_progress is not None else 0
    cursor_at_start = cursor is None or cursor == {"epoch": 1, "group_pos": rank, "row_pos": 0}
    epoch_check_armed = (epoch_progress["complete_from_start"] if epoch_progress is not None
                         else not exact_resume or cursor_at_start)
    pending_batch = None
    source_exhausted = False

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch, cursor, read_epoch, accepted_in_epoch, epoch_check_armed, empty_rank, pending_batch
        nonlocal source_exhausted
        if pending_batch is None:
            item = next(batches, None)
            if item is None:
                source_exhausted = True
                return
            doc_batch, position = item
        else:
            doc_batch, position = pending_batch
            pending_batch = None
        if isinstance(position, dict):
            pq_idx, rg_idx, epoch = position["pq_idx"], position["rg_idx"], position["epoch"]
            refs = position["refs"]
            next_cursor = position["cursor"]
        else:
            pq_idx, rg_idx, epoch, row_offset = position
            next_row = row_offset + len(doc_batch)
            refs = [(epoch, pq_idx, rg_idx, row_idx) for row_idx in range(row_offset, next_row)]
            next_cursor = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch, "row_offset": next_row}

        if isinstance(position, dict) and position.get("empty_rank"):
            empty_rank = True
            logger.warning(
                "Rank %s has no row groups for '%s'; yielding zero-target batches for global evaluation.",
                rank, split,
            )
            return

        if read_epoch is None:
            read_epoch = epoch
        elif epoch != read_epoch:
            if epoch < read_epoch:
                raise ValueError("Dataloader read epoch moved backwards.")
            if epoch_check_armed and accepted_in_epoch == 0:
                if bad_sample_policy == "skip" and world_size > 1:
                    empty_rank = True
                    pending_batch = (doc_batch, position)
                    exhausted_epoch = read_epoch
                    read_epoch = epoch
                    accepted_in_epoch = 0
                    logger.warning(
                        "Rank %s had no valid documents in complete read epoch %s; "
                        "yielding zero-target batches for global training.", rank, exhausted_epoch,
                    )
                    return
                raise ValueError(
                    f"The '{split}' split had no valid documents in complete read epoch {read_epoch} "
                    f"on rank {rank}; rejected {bad_sample_stats['rejected_rows']} rows."
                )
            read_epoch = epoch
            accepted_in_epoch = 0
            epoch_check_armed = True

        if isinstance(position, dict) and "rejection" in position:
            rejected = position["rejection"]
            batch_metrics["documents_read"] += rejected["count"]
            if batch_read_refs is not None:
                batch_read_refs.extend([list(ref) for ref in position.get("read_refs", [])])
            reject_sample((epoch, pq_idx, rg_idx, None), rejected["reason"],
                          rejected.get("error"), count=rejected["count"])
        else:
            batch_metrics["documents_read"] += len(refs)
            if batch_read_refs is not None:
                batch_read_refs.extend([list(ref) for ref in refs])
            valid_texts, valid_refs = [], []
            for text_value, ref in zip(doc_batch, refs):
                if not isinstance(text_value, str):
                    reject_sample(ref, "invalid_text_type", type(text_value).__name__)
                elif not text_value.strip():
                    reject_sample(ref, "empty_text", "empty or whitespace-only document")
                elif max_document_chars is not None and len(text_value) > max_document_chars:
                    reject_sample(ref, "overlong_characters", f"{len(text_value)} > {max_document_chars}")
                else:
                    valid_texts.append(text_value)
                    valid_refs.append(ref)
            token_lists = []
            if valid_texts:
                try:
                    token_lists = tokenizer.encode(
                        valid_texts, prepend=bos_token, num_threads=tokenizer_threads,
                    )
                    if len(token_lists) != len(valid_refs):
                        raise ValueError("Tokenizer returned a different number of documents")
                except Exception:
                    # A batch failure has no row identity; retry one row at
                    # a time only on this rare path to isolate the source.
                    token_lists = [encode_one(text_value, ref)
                                   for text_value, ref in zip(valid_texts, valid_refs)]
                else:
                    token_lists = [tokens if validate_tokens(tokens, ref) else None
                                   for tokens, ref in zip(token_lists, valid_refs)]
            for tokens, ref in zip(token_lists, valid_refs):
                if tokens is not None:
                    doc_buffer.append(prepare_document(tokens, ref))
                    if lossless:
                        doc_offsets.append(1)
                    if _track_state:
                        doc_refs.append(ref)
                    accepted_in_epoch += 1
                    batch_metrics["documents_accepted"] += 1
        if _track_state:
            cursor = next_cursor

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = torch.device(device).type == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    real_token_buffer = torch.empty((B, row_capacity), dtype=torch.bool)
    document_buffer = (
        torch.empty((B, row_capacity), dtype=torch.int32, pin_memory=use_cuda)
        if independent_documents else None
    )
    # CPU-only views share the preallocated storage. Write token lists directly
    # instead of allocating and copying a temporary tensor for every document.
    token_rows = row_buffer.numpy()
    document_rows = document_buffer.numpy() if independent_documents else None
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)
    document_ids = torch.empty((B, T), dtype=torch.int32, device=device) if independent_documents else None
    provenance_cache = None
    if track_packed_refs and _track_state:
        provenance_cache = _RowGroupProvenanceCache(parquet_paths)
        _resources.callback(provenance_cache.close)

    turn, arrivals = 0, []
    pending_tail = sum(len(doc) - offset for doc, offset in zip(doc_buffer, doc_offsets)
                       if offset > 1) if lossless else 0
    if fair and resume_state_dict:
        turn = resume_state_dict["packing_turn"]
        arrivals = list(resume_state_dict["packing_arrivals"])
        if (type(turn) is not int or turn < 0 or len(arrivals) != len(doc_buffer)
                or any(type(t) is not int or not 0 <= t <= turn for t in arrivals)):
            raise ValueError("Invalid fair packing queue")

    def provenance_by_ref(ref):
        _, source_pq, source_rg, source_row = ref
        return provenance_cache.get(source_pq, source_rg, source_row)

    while True:
        # Snapshot the cursor and ordered buffer before packing the unconsumed batch.
        state_dict = {}
        if _track_state:
            state_dict = {
                "version": _STATE_VERSION,
                "config": config.copy(),
                "cursor": None if cursor is None else cursor.copy(),
                "buffer": doc_refs.copy(),
                "bad_sample_stats": json.loads(json.dumps(bad_sample_stats)),
                "empty_rank": empty_rank,
                "read_epoch_progress": {"epoch": read_epoch, "accepted": accepted_in_epoch,
                                        "complete_from_start": epoch_check_armed},
            }
            if lossless:
                state_dict["buffer_offsets"] = doc_offsets.copy()
            if length_mix:
                state_dict["length_mix_state"] = [balance, rows_seen]
            if fair:
                state_dict.update(packing_turn=turn, packing_arrivals=arrivals.copy())
        rejected_before = bad_sample_stats["rejected_rows"]
        batch_metrics = {
            "documents_read": 0, "documents_accepted": 0,
            "documents_packed": 0, "documents_cropped": 0,
            "cropped_tokens": 0, "documents_started": 0,
            "continuation_chunks": 0, "document_body_tokens": 0,
        }
        packed_refs = [] if track_packed_refs and _track_state else None
        batch_metrics.update(long_chunks=0, short_chunks=0, short_fragments=0,
                             long_cropped_tokens=0, pending_tail_delta=0)
        if fair:
            batch_metrics["wait_turns"] = 0
        previous_group = None
        adjacent_pairs = same_group_pairs = 0
        batch_read_refs = [] if track_packed_refs and _track_state else None
        overlap_spans = []
        batch_metrics.update(long_body_tokens=0, overlap_tokens=0)
        for row_idx in range(B):
            pos = 0
            document_index = 0
            while pos < row_capacity:
                remaining = row_capacity - pos
                if (empty_rank or (source_exhausted and not doc_buffer)
                        or (lossless and remaining < 2)):
                    break
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size and not source_exhausted:
                    refill_buffer()
                    if fair:
                        arrivals.extend([turn] * (len(doc_buffer) - len(arrivals)))
                    if empty_rank:
                        break
                if empty_rank or not doc_buffer:
                    continue

                best_idx = 0 if lossless and pos == 0 else -1
                if length_mix and pos == 0:
                    # Two logical length buckets. Periodically serve the oldest entry
                    # even if its bucket is over quota, so neither bucket can starve.
                    if rows_seen % 16 != 15:
                        want_long = balance + long_doc_fraction * T >= T / 2
                        best_idx = next((i for i, d in enumerate(doc_buffer)
                                         if (len(d) > row_capacity) == want_long), 0)
                    rows_seen += 1
                if best_idx < 0:
                    best_len = 0
                    for i, doc in enumerate(doc_buffer):
                        doc_len = len(doc) - doc_offsets[i] + 1 if lossless else len(doc)
                        if context_overlap and doc_offsets[i] > 1:
                            doc_len += min(context_overlap, doc_offsets[i] - 1)
                        if doc_len <= remaining and doc_len > best_len:
                            best_idx = i
                            best_len = doc_len
                            if fair or doc_len == remaining:
                                break  # oldest fit, or first maximal fit
                    if best_idx < 0 and not lossless:
                        best_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                if best_idx < 0:
                    # No complete document fits. Keep the buffer for the next row.
                    break
                doc = doc_buffer[best_idx]
                ref = doc_refs[best_idx] if _track_state else None
                original_length = len(doc)
                offset = doc_offsets[best_idx] if lossless else 1
                overlap = min(context_overlap, offset - 1)
                next_offset = min(original_length, offset + remaining - 1 - overlap)
                if fair:
                    batch_metrics["wait_turns"] += turn - arrivals.pop(best_idx)
                    turn += 1
                is_long = original_length > row_capacity
                batch_metrics["long_chunks" if is_long else "short_chunks"] += 1
                if lossless:
                    # Sum only committed deltas across steps and ranks, including resumed tails.
                    batch_metrics["pending_tail_delta"] += (original_length - next_offset if offset == 1
                                                            else offset - next_offset)
                if lossless and next_offset < original_length:
                    doc_offsets[best_idx] = next_offset
                    if fair:
                        # Give other documents a turn before resuming this tail.
                        doc_buffer.append(doc_buffer.pop(best_idx))
                        doc_offsets.append(doc_offsets.pop(best_idx))
                        if _track_state:
                            doc_refs.append(doc_refs.pop(best_idx))
                        arrivals.append(turn)
                else:
                    doc_buffer.pop(best_idx)
                    if lossless:
                        doc_offsets.pop(best_idx)
                    if _track_state:
                        doc_refs.pop(best_idx)
                batch_metrics["documents_packed"] += 1
                batch_metrics["documents_started"] += offset == 1
                if ref is not None and offset == 1:
                    group = (ref[1], ref[2])
                    if previous_group is not None:
                        adjacent_pairs += 1
                        same_group_pairs += group == previous_group
                    previous_group = group
                batch_metrics["continuation_chunks"] += offset > 1
                if lossless:
                    if offset != 1 or next_offset < original_length:
                        doc = [bos_token, *doc[offset - overlap:next_offset]]
                    cropped_tokens = 0
                elif len(doc) > remaining:
                    cropped_tokens = len(doc) - remaining
                    batch_metrics["documents_cropped"] += 1
                    batch_metrics["cropped_tokens"] += cropped_tokens
                    if is_long:
                        batch_metrics["long_cropped_tokens"] += cropped_tokens
                    doc = doc[:remaining]
                else:
                    cropped_tokens = 0
                if not doc:
                    raise ValueError("Tokenizer produced an empty document; packing cannot advance.")
                fresh = len(doc) - 1 - overlap
                batch_metrics["document_body_tokens"] += fresh
                if is_long:
                    batch_metrics["long_body_tokens"] += fresh
                if length_mix:
                    balance = max(-T, min(T, balance + fresh * (long_doc_fraction - is_long)))
                if overlap:
                    overlap_spans.append((row_idx, pos, pos + overlap))
                    batch_metrics["overlap_tokens"] += overlap
                if context_overlap or length_mix:
                    # Weight segment lengths by new body targets, excluding replayed prefixes.
                    bucket = max(0, ((len(doc) - 1) * 32 - 1) // T)
                    key = f"context_bin_{bucket}"
                    batch_metrics[key] = batch_metrics.get(key, 0) + fresh
                if not is_long and (offset > 1 or len(doc) < original_length):
                    batch_metrics["short_fragments"] += 1
                end = pos + len(doc)
                if packed_refs is not None:
                    # In continuous mode the previous segment predicts this BOS.
                    if pos and not independent_documents:
                        packed_refs[-1]["supervised_tokens"] += 1
                    input_count = max(0, min(end, T) - pos)
                    packed_entry = {
                        "ref": list(ref), "file": parquet_paths[ref[1]],
                        "row": row_idx, "start": pos,
                        "original_tokens": original_length,
                        "placed_tokens": len(doc), "input_tokens": input_count,
                        "supervised_tokens": fresh,
                        "cropped_tokens": cropped_tokens, "document_offset": offset,
                    }
                    packed_entry.update(provenance_by_ref(ref))
                    if overlap:
                        packed_entry.update(overlap_tokens=overlap, document_offset=offset - overlap)
                    packed_refs.append(packed_entry)
                token_rows[row_idx, pos:end] = doc
                if independent_documents:
                    document_rows[row_idx, pos:end] = document_index
                    document_index += 1
                pos = end
            # Real tokens always form a contiguous prefix, even on an empty rank.
            real_token_buffer[row_idx, :pos] = True
            if pos < row_capacity:
                real_token_buffer[row_idx, pos:] = False
                token_rows[row_idx, pos:] = bos_token
                if independent_documents:
                    document_rows[row_idx, pos:] = -1

        if source_exhausted and not batch_metrics["documents_packed"] and not empty_rank:
            return
        if empty_rank:
            batch_metrics["dummy_no_valid_data"] = True

        # Copy to pinned CPU buffer, then single HtoD transfer
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        for row, start, stop in overlap_spans:
            cpu_targets[row, start:stop] = -1
        real_targets = real_token_buffer[:, 1:]
        synthetic_targets = ~real_targets
        cpu_targets.masked_fill_(synthetic_targets, -1)
        boundary_count = 0
        if independent_documents:
            # A target at a boundary predicts the next document's BOS from
            # the previous document. It is not a valid independent-doc target.
            boundary_targets = document_buffer[:, :-1] != document_buffer[:, 1:]
            boundary_count = int((boundary_targets & real_targets).sum().item())
            cpu_targets.masked_fill_(boundary_targets, -1)

        pending_tail += batch_metrics["pending_tail_delta"]
        batch_metrics["pending_tail_tokens"] = pending_tail

        batch_metrics.update({
            "packed_adjacent_pairs": adjacent_pairs,
            "packed_same_group_pairs": same_group_pairs,
            "input_tokens": B * T,
            "supervised_tokens": int((cpu_targets != -1).sum().item()),
            "boundary_targets_masked": boundary_count,
            "input_bos_tokens": int((cpu_inputs == bos_token).sum().item()),
            "target_bos_tokens": int((cpu_targets == bos_token).sum().item()),
            "padding_tokens": int((~real_token_buffer[:, :-1]).sum().item()),
            "synthetic_targets_masked": int(synthetic_targets.sum().item()),
            "rejected_rows_during_batch": bad_sample_stats["rejected_rows"] - rejected_before,
        })

        state_dict.update(pq_idx=pq_idx, rg_idx=rg_idx, epoch=epoch)
        if row_group_cache is not None:
            state_dict["row_group_cache_stats"] = row_group_cache.stats()
        state_dict["batch_metrics"] = batch_metrics
        state_dict["bad_sample_stats_after"] = json.loads(json.dumps(bad_sample_stats))
        if packed_refs is not None:
            state_dict["packed_refs"] = packed_refs
            state_dict["read_refs"] = batch_read_refs

        # Complete each copy before yielding: the pinned CPU staging buffers
        # are rewritten as soon as the generator advances to the next batch.
        # Async prefetch would require separate slots and completion events.
        gpu_buffer.copy_(cpu_buffer, non_blocking=False)
        if independent_documents:
            document_ids.copy_(document_buffer[:, :-1], non_blocking=False)
            yield inputs, targets, state_dict, document_ids
        else:
            yield inputs, targets, state_dict
        if empty_rank and split == "train":
            # Retry the next read epoch after this synchronized zero-target
            # batch; shuffled group ownership can change between epochs.
            empty_rank = False
        if finite and (empty_rank or (source_exhausted and not doc_buffer)):
            return

def tokenizing_distributed_data_loader_bos_bestfit(*args, report_eval_stats=False, **kwargs):
    """Omit replay state, optionally preserving evaluation batch statistics."""
    for batch in tokenizing_distributed_data_loader_with_state_bos_bestfit(
        *args, **kwargs, _track_state=False,
    ):
        if len(batch) == 4:
            inputs, targets, state, document_ids = batch
        else:
            inputs, targets, state = batch
            document_ids = None
        if report_eval_stats:
            yield inputs, targets, state, document_ids
        elif document_ids is not None:
            yield inputs, targets, document_ids
        else:
            yield inputs, targets
