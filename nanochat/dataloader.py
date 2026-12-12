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
from collections import defaultdict

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import get_parquet_paths

_STATE_VERSION = 1


def _document_batches(
    split, resume_state_dict, tokenizer_batch_size, data_dir=None, *,
    parquet_paths=None, include_row_offset=False,
):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Each yield has a text batch and its position (pq_idx, rg_idx, epoch).
    With include_row_offset, the position also includes the batch's first row in the group.
    A resume cursor with row_offset starts at that row; older cursors skip to the next round.
    """
    _, ddp_rank, _, ddp_world_size = get_dist_info()

    if parquet_paths is None:
        parquet_paths = get_parquet_paths(split, data_dir)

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
    for position, (pq_idx, rg_idx, row_idx) in enumerate(doc_refs):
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
    buffer_size=1000, data_dir=None, *, _track_state=True,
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
    row_capacity = T + 1
    parquet_paths = get_parquet_paths(split, data_dir)
    bos_token = tokenizer.get_bos_token_id()
    exact_resume = resume_state_dict is not None and "version" in resume_state_dict
    if _track_state or exact_resume:
        _, rank, _, world_size = get_dist_info()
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
        }

    cursor = resume_state_dict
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
        if cursor is not None:
            pq_idx, rg_idx, epoch = cursor["pq_idx"], cursor["rg_idx"], cursor["epoch"]
        doc_refs = [tuple(ref) for ref in resume_state_dict["buffer"]]
        texts = _restore_buffer_texts(parquet_paths, doc_refs)
        for i in range(0, len(texts), tokenizer_batch_size):
            doc_buffer.extend(tokenizer.encode(
                texts[i:i+tokenizer_batch_size], prepend=bos_token, num_threads=tokenizer_threads,
            ))
        del texts
    batches = _document_batches(
        split, cursor, tokenizer_batch_size, parquet_paths=parquet_paths, include_row_offset=True,
    )

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch, cursor
        doc_batch, (pq_idx, rg_idx, epoch, row_offset) = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        doc_buffer.extend(token_lists)
        if _track_state:
            next_row = row_offset + len(doc_batch)
            doc_refs.extend((pq_idx, rg_idx, row_idx) for row_idx in range(row_offset, next_row))
            cursor = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch, "row_offset": next_row}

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
