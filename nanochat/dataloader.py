"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048

Compared to the original tokenizing_distributed_data_loader:
BOS-aligned loses ~35% of tokens to cropping, but ensures that
there are fewer "confusing" tokens in the train/val batches as every token can
now attend back to the BOS token and sees the full context of the document.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

import hashlib
import json
import os
import random
from collections import OrderedDict, defaultdict

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import get_parquet_paths

_STATE_VERSION = 2
_SHUFFLE_ALGORITHM = "hierarchical_v1"
DEFAULT_DATA_SHUFFLE_SEED = 42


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


def _shuffled_document_batches(parquet_paths, groups, resume_cursor, tokenizer_batch_size, shuffle_seed):
    """Yield shuffled training documents with physical refs and a logical next-read cursor."""
    _, rank, _, world_size = get_dist_info()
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
            for group_pos in range(start_group_pos, len(groups), world_size):
                pq_idx, rg_idx, row_count = groups[group_order[group_pos]]
                row_pos = start_row_pos if group_pos == start_group_pos else 0
                if row_pos >= row_count:
                    raise ValueError("Shuffled dataloader cursor is past its row group.")
                row_order = list(range(row_count))
                random.Random(_shuffle_seed(shuffle_seed, epoch, "rows", pq_idx, rg_idx)).shuffle(row_order)
                pf = file_cache.get(pq_idx)
                texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
                if len(texts) != row_count:
                    raise ValueError("Training row group changed after its manifest was built.")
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


def _document_batches(
    split, resume_state_dict, tokenizer_batch_size, data_dir=None, *,
    parquet_paths=None, include_row_offset=False, shuffle_seed=None, row_groups=None,
):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Sequential splits yield a text batch and its physical position.
    Shuffled training yields a batch and its physical refs plus logical next-read cursor.
    """
    _, ddp_rank, _, ddp_world_size = get_dist_info()

    if parquet_paths is None:
        parquet_paths = get_parquet_paths(split, data_dir)

    if split == "train" and shuffle_seed is not None:
        if row_groups is None:
            row_groups = _training_row_groups(parquet_paths)
        yield from _shuffled_document_batches(
            parquet_paths, row_groups, resume_state_dict, tokenizer_batch_size, shuffle_seed,
        )
        return

    epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1

    while True:  # iterate infinitely (multi-epoch)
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
                rank_offset = (ddp_rank - start) % ddp_world_size
                for rg_idx in range(start + rank_offset - shard_offset, pf.num_row_groups, ddp_world_size):
                    row_offset = 0
                    if resume_state_dict is not None and (pq_idx, rg_idx) == (
                        resume_state_dict["pq_idx"], resume_state_dict["rg_idx"]
                    ):
                        row_offset = resume_state_dict.get("row_offset", 0)
                        if row_offset == pf.metadata.row_group(rg_idx).num_rows:
                            continue
                    batch = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
                    for i in range(row_offset, len(batch), tokenizer_batch_size):
                        yielded = True
                        position = (pq_idx, rg_idx, epoch)
                        if include_row_offset:
                            position += (i,)
                        yield batch[i:i+tokenizer_batch_size], position
        # A partial resumed epoch may be empty. A full epoch must supply data.
        if not yielded and resume_state_dict is None:
            raise ValueError(
                f"The '{split}' split produced no rows for rank {ddp_rank} of {ddp_world_size}. "
                "Check the dataset and use fewer ranks or create more nonempty Parquet row groups."
            )
        resume_state_dict = None
        epoch += 1


def _dataset_signature(parquet_paths):
    # Detect common changes to the ordered dataset without reading every training row.
    shards = []
    for path in parquet_paths:
        info = os.stat(path)
        shards.append((os.path.abspath(path), info.st_size, info.st_mtime_ns))
    return hashlib.sha256(json.dumps(shards).encode()).hexdigest()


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


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, data_dir=None, *, shuffle_seed=DEFAULT_DATA_SHUFFLE_SEED, _track_state=True,
):
    """
    BOS-aligned dataloader with Best-Fit Cropping.

    Reduces token waste compared to simple greedy cropping by searching a buffer
    for documents that fit well, while maintaining 100% utilization (no padding).

    Algorithm for each row:
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    Key properties:
    - Every row starts with BOS
    - 100% utilization (no padding, every token is trained on)
    - Approximately 35% of all tokens are discarded due to cropping

    The state yielded with a batch replays that batch on resume. This lets the
    trainer save its prefetched, unconsumed batch without copying tokens off the device.
    """
    if tokenizer_batch_size <= 0 or buffer_size <= 0:
        raise ValueError("tokenizer_batch_size and buffer_size must be positive.")
    row_capacity = T + 1
    parquet_paths = get_parquet_paths(split, data_dir)
    bos_token = tokenizer.get_bos_token_id()
    shuffle_enabled = split == "train"
    if shuffle_enabled and (not isinstance(shuffle_seed, int) or isinstance(shuffle_seed, bool)):
        raise ValueError("shuffle_seed must be an integer for the train split.")
    row_groups = _training_row_groups(parquet_paths) if shuffle_enabled else None
    exact_resume = resume_state_dict is not None and "version" in resume_state_dict
    if resume_state_dict is not None and not exact_resume:
        raise ValueError("Unsupported dataloader state without a version.")
    if shuffle_enabled or _track_state or exact_resume:
        _, rank, _, world_size = get_dist_info()
    if _track_state or exact_resume:
        config = {
            "rank": rank,
            "world_size": world_size,
            "split": split,
            "batch_size": B,
            "sequence_length": T,
            "buffer_size": buffer_size,
            "tokenizer_batch_size": tokenizer_batch_size,
            "bos_token": bos_token,
            "dataset_signature": _dataset_signature(parquet_paths),
            "manifest_signature": _manifest_signature(row_groups) if shuffle_enabled else None,
            "shuffle_seed": shuffle_seed if shuffle_enabled else None,
            "shuffle_algorithm": _SHUFFLE_ALGORITHM if shuffle_enabled else "sequential",
        }

    cursor = {"epoch": 1, "group_pos": rank, "row_pos": 0} if shuffle_enabled else None
    doc_refs = []
    doc_buffer = []
    pq_idx, rg_idx, epoch = 0, 0, 1
    if exact_resume:
        if resume_state_dict["version"] != _STATE_VERSION:
            raise ValueError(f"Unsupported dataloader state version {resume_state_dict['version']}.")
        saved_config = resume_state_dict["config"]
        for key, value in config.items():
            if saved_config.get(key) != value:
                raise ValueError(
                    f"Dataloader resume mismatch for {key}: checkpoint has {saved_config.get(key)!r}, current value is {value!r}."
                )
        cursor = resume_state_dict["cursor"]
        pq_idx = resume_state_dict.get("pq_idx", pq_idx)
        rg_idx = resume_state_dict.get("rg_idx", rg_idx)
        epoch = resume_state_dict.get("epoch", epoch)
        doc_refs = [tuple(ref) for ref in resume_state_dict["buffer"]]
        texts = _restore_buffer_texts(parquet_paths, doc_refs)
        for i in range(0, len(texts), tokenizer_batch_size):
            doc_buffer.extend(tokenizer.encode(
                texts[i:i+tokenizer_batch_size], prepend=bos_token, num_threads=tokenizer_threads,
            ))
        del texts
    batches = _document_batches(
        split, cursor, tokenizer_batch_size, parquet_paths=parquet_paths, include_row_offset=True,
        shuffle_seed=shuffle_seed if shuffle_enabled else None, row_groups=row_groups,
    )

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch, cursor
        doc_batch, position = next(batches)
        if shuffle_enabled:
            pq_idx, rg_idx, epoch = position["pq_idx"], position["rg_idx"], position["epoch"]
            refs = position["refs"]
            next_cursor = position["cursor"]
        else:
            pq_idx, rg_idx, epoch, row_offset = position
            next_row = row_offset + len(doc_batch)
            refs = [(epoch, pq_idx, rg_idx, row_idx) for row_idx in range(row_offset, next_row)]
            next_cursor = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch, "row_offset": next_row}
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        if len(token_lists) != len(refs):
            raise ValueError("Tokenizer returned a different number of documents than the data reader.")
        doc_buffer.extend(token_lists)
        if _track_state:
            doc_refs.extend(refs)
            cursor = next_cursor

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = device == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # for building rows without creating Python lists
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        # Snapshot the cursor and ordered buffer before packing the unconsumed batch.
        state_dict = {}
        if _track_state:
            state_dict = {
                "version": _STATE_VERSION,
                "config": config.copy(),
                "cursor": None if cursor is None else cursor.copy(),
                "buffer": doc_refs.copy(),
            }
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx < 0:
                    # No doc fits: crop the shortest document to fill the remaining space.
                    best_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                doc = doc_buffer.pop(best_idx)
                if _track_state:
                    doc_refs.pop(best_idx)
                if len(doc) > remaining:
                    doc = doc[:remaining]
                end = pos + len(doc)
                row_buffer[row_idx, pos:end] = torch.tensor(doc, dtype=torch.long)
                pos = end

        # Copy to pinned CPU buffer, then single HtoD transfer
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])

        state_dict.update(pq_idx=pq_idx, rg_idx=rg_idx, epoch=epoch)

        # Single HtoD copy into persistent GPU buffer and yield
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state_dict

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, _ in tokenizing_distributed_data_loader_with_state_bos_bestfit(
        *args, **kwargs, _track_state=False,
    ):
        yield inputs, targets
