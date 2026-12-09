"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, splits a document to fill exactly
   - 100% utilization (no padding) without silently discarding the suffix

Each carried suffix is prefixed with a synthetic BOS token. This keeps every
packed fragment explicitly delimited while retaining the original document
tokens. The historical ``shortest`` policy remains available for ablations.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/data_loaders/dataloader.py#L78-L117
"""

import os
import queue
import threading
import time
from bisect import bisect_right, insort_right
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
import torch

from nanochat.common import get_dist_info
from nanochat.data_quality.data_integrity import (
    stat_signature as _stat_signature,
)
from nanochat.data_quality.data_integrity import (
    verify_directory_contract as _verify_directory_contract,
)
from nanochat.data_quality.data_integrity import (
    verify_file_contract as _verify_file_contract,
)
from nanochat.packing.packer_state import (
    COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM,
    EXACT_RESUME_CONTRACT_SCHEMA,
    build_exact_snapshot_state,
    freeze_token_document,
    restore_exact_snapshot_state,
)

_DATA_ORDER_ALGORITHM = COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM
_UINT64_MASK = (1 << 64) - 1
_PARQUET_READ_COUNTERS = (
    "source_rows",
    "valid_documents",
    "skipped_null",
    "skipped_empty",
    "skipped_whitespace",
    "invalid_type",
    "empty_batch_count",
)


def _parquet_read_counters(saved=None):
    counters = dict.fromkeys(_PARQUET_READ_COUNTERS, 0)
    if saved is not None:
        if not isinstance(saved, dict):
            raise ValueError("parquet_read_stats must be an object")
        for name in counters:
            count = saved.get(name, 0)
            if type(count) is not int or count < 0:
                raise ValueError(f"parquet_read_stats.{name} must be a non-negative integer")
            counters[name] = count
    return counters


def _mix_uint64(value):
    """Stable SplitMix64 finalizer used as the keyed Feistel round function."""
    value &= _UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return value ^ (value >> 31)


class _CompactWeightedSchedule:
    """Random-access weighted schedule without expanding repeated data units.

    ``cumulative_weights`` describes the conceptual expanded sequence. A keyed
    Feistel permutation shuffles occurrence indices in constant memory; cycle
    walking restricts the power-of-two Feistel domain back to the exact number
    of weighted occurrences.
    """

    __slots__ = (
        "_units",
        "_cumulative_weights",
        "_occurrence_count",
        "_padded_count",
        "_half_bits",
        "_half_mask",
        "_round_keys",
    )

    def __init__(
        self,
        units,
        cumulative_weights,
        occurrence_count,
        padded_count,
        *,
        data_order_seed,
        epoch,
    ):
        self._units = units
        self._cumulative_weights = cumulative_weights
        self._occurrence_count = occurrence_count
        self._padded_count = padded_count

        domain_bits = max(2, (occurrence_count - 1).bit_length())
        if domain_bits % 2:
            domain_bits += 1
        self._half_bits = domain_bits // 2
        self._half_mask = (1 << self._half_bits) - 1
        key_material = sha256(
            (f"{_DATA_ORDER_ALGORITHM}:{data_order_seed}:{epoch}").encode("ascii")
        ).digest()
        self._round_keys = tuple(
            int.from_bytes(key_material[offset : offset + 8], "little")
            for offset in range(0, 32, 8)
        )

    def __len__(self):
        return self._padded_count

    def _permute_domain(self, value):
        left = value >> self._half_bits
        right = value & self._half_mask
        for round_key in self._round_keys:
            left, right = (
                right,
                left ^ (_mix_uint64(right ^ round_key) & self._half_mask),
            )
        return (left << self._half_bits) | right

    def _permuted_occurrence(self, occurrence):
        candidate = occurrence
        while True:
            candidate = self._permute_domain(candidate)
            if candidate < self._occurrence_count:
                return candidate

    def __getitem__(self, position):
        if not isinstance(position, int):
            raise TypeError("schedule position must be an integer")
        if position < 0:
            position += self._padded_count
        if position < 0 or position >= self._padded_count:
            raise IndexError("schedule position out of range")
        occurrence = self._permuted_occurrence(position % self._occurrence_count)
        unit_index = bisect_right(self._cumulative_weights, occurrence)
        return self._units[unit_index]


def _clone_tensor_batch(item):
    """Detach reusable loader buffers before a background producer advances.

    The Base loaders reuse their pinned CPU and device staging tensors.  Without
    this snapshot, a prefetch thread can resume the generator and overwrite a
    queued batch while the training stream is still consuming it. Tensor clones
    are ordered on the producer stream and make queue ownership explicit. CUDA
    completion is returned as events so the consumer can add a stream dependency
    without forcing the producer thread to wait on the host.
    """
    if isinstance(item, tuple):
        snapshot = tuple(
            value.clone() if isinstance(value, torch.Tensor) else value for value in item
        )
    elif isinstance(item, list):
        snapshot = [value.clone() if isinstance(value, torch.Tensor) else value for value in item]
    else:
        snapshot = item.clone() if isinstance(item, torch.Tensor) else item

    values = snapshot if isinstance(snapshot, (tuple, list)) else (snapshot,)
    cuda_devices = {
        value.device
        for value in values
        if isinstance(value, torch.Tensor) and value.device.type == "cuda"
    }
    ready_events = []
    for device in sorted(cuda_devices, key=str):
        with torch.cuda.device(device):
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            ready_events.append((device, ready))
    return snapshot, tuple(ready_events)


def _snapshot_tensor_batch(item):
    """Return an owned tensor snapshot that is ready for immediate host use.

    The synchronous helper preserves the original standalone contract used by
    tests and non-prefetch callers. ``AsyncPrefetchIterator`` uses
    ``_clone_tensor_batch`` directly and waits on CUDA events from the consumer
    stream, avoiding a CPU-side synchronize for every prefetched micro-batch.
    """
    snapshot, ready_events = _clone_tensor_batch(item)
    for _device, ready in ready_events:
        ready.synchronize()
    return snapshot


class _PrefetchedTensorBatch:
    """Internal queue item carrying producer-stream completion events."""

    __slots__ = ("value", "ready_events")

    def __init__(self, value, ready_events):
        self.value = value
        self.ready_events = ready_events


class AsyncPrefetchIterator:
    """
    Background-thread prefetch wrapper for generator-style dataloaders.

    The wrapped iterator preserves item order and surfaces producer exceptions on
    the consumer thread. It is intentionally generic so base/MID/SFT loaders can
    opt in without changing their batch contract.
    """

    _STOP = object()

    def __init__(self, iterable, max_prefetch=2, name="async_dataloader", *, cuda_prefetch_device=None):
        if max_prefetch < 1:
            raise ValueError("max_prefetch must be >= 1")
        self.cuda_prefetch_device = (
            None if cuda_prefetch_device is None else torch.device(cuda_prefetch_device)
        )
        if self.cuda_prefetch_device is not None and self.cuda_prefetch_device.type != "cuda":
            raise ValueError("the dedicated prefetch stream requires a CUDA device")
        self.iterator = iter(iterable)
        self.queue = queue.Queue(maxsize=max_prefetch)
        self.closed = False
        self.produced_count = 0
        self.consumed_count = 0
        self.producer_block_sec = 0.0
        self.consumer_wait_sec = 0.0
        self.queue_size_sum = 0
        self.queue_size_samples = 0
        self.thread = threading.Thread(target=self._worker, name=name, daemon=True)
        self.thread.start()

    def _sample_queue_size(self):
        self.queue_size_sum += self.queue.qsize()
        self.queue_size_samples += 1

    def _put(self, item):
        started = time.perf_counter()
        while not self.closed:
            try:
                self.queue.put(item, timeout=0.05)
                self.producer_block_sec += time.perf_counter() - started
                self.produced_count += 1
                self._sample_queue_size()
                return True
            except queue.Full:
                continue
        self.producer_block_sec += time.perf_counter() - started
        return False

    def _worker(self):
        with ExitStack() as stream_context:
            try:
                if self.cuda_prefetch_device is not None:
                    stream = torch.cuda.Stream(device=self.cuda_prefetch_device)
                    stream_context.enter_context(torch.cuda.stream(stream))
                for item in self.iterator:
                    if self.closed:
                        break
                    snapshot, ready_events = _clone_tensor_batch(item)
                    item = _PrefetchedTensorBatch(snapshot, ready_events)
                    if not self._put(item):
                        break
            except BaseException as exc:
                if not self.closed:
                    self._put(exc)
            finally:
                close = getattr(self.iterator, "close", None)
                if callable(close):
                    try:
                        close()
                    except BaseException as exc:
                        if not self.closed:
                            self._put(exc)
                if not self.closed:
                    self._put(self._STOP)

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed:
            raise StopIteration
        started = time.perf_counter()
        item = self.queue.get()
        self.consumer_wait_sec += time.perf_counter() - started
        self._sample_queue_size()
        if item is self._STOP:
            # Exhaustion is terminal. Mark the iterator closed before exposing
            # StopIteration so repeated next() calls cannot wait forever on an
            # empty queue after the producer thread has exited.
            self.close()
            raise StopIteration
        if isinstance(item, BaseException):
            # A producer failure is terminal too. Closing here releases the
            # source iterator and makes any accidental retry fail fast.
            self.close()
            raise item
        if isinstance(item, _PrefetchedTensorBatch):
            # Establish a device-side dependency instead of blocking the CPU
            # producer with Event.synchronize(). This keeps the queued clone
            # correct even if the consumer selected a different CUDA stream.
            streams = {}
            for device, ready in item.ready_events:
                with torch.cuda.device(device):
                    stream = torch.cuda.current_stream(device)
                    stream.wait_event(ready)
                    streams[device] = stream
            item = item.value
            if streams:
                values = item if isinstance(item, (tuple, list)) else (item,)
                for value in values:
                    if isinstance(value, torch.Tensor) and value.device in streams:
                        # Waiting orders the producer's writes. Recording also
                        # prevents allocator reuse while consumer kernels read.
                        value.record_stream(streams[value.device])
        self.consumed_count += 1
        return item

    def close(self):
        was_closed = self.closed
        self.closed = True
        if not was_closed:
            try:
                # Wake a consumer that may already be blocked in queue.get().
                # The producer intentionally skips its own _STOP once closed.
                self.queue.put_nowait(self._STOP)
            except queue.Full:
                pass
        if threading.current_thread() is not self.thread:
            # Queue waits poll every 50 ms. A bounded join releases generator
            # resources immediately in the normal case without risking an
            # unbounded shutdown on slow storage; the worker closes its own
            # iterator safely when a pending read eventually returns.
            self.thread.join(timeout=1.0)

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        self.close()

    def stats(self):
        """Return inexpensive, best-effort prefetch health counters.

        Queue occupancy is sampled on producer/consumer transitions, so it is
        a diagnostic approximation rather than a high-frequency profiler.
        """
        mean_size = (
            self.queue_size_sum / self.queue_size_samples if self.queue_size_samples else 0.0
        )
        return {
            "enabled": True,
            "queue_capacity": self.queue.maxsize,
            "queue_size": self.queue.qsize(),
            "queue_utilization": self.queue.qsize() / self.queue.maxsize,
            "queue_utilization_mean": mean_size / self.queue.maxsize,
            "produced_count": self.produced_count,
            "consumed_count": self.consumed_count,
            "producer_block_sec": self.producer_block_sec,
            "consumer_wait_sec": self.consumer_wait_sec,
        }


def maybe_async_prefetch(
    iterable,
    enabled=False,
    max_prefetch=2,
    name="async_dataloader",
    *,
    cuda_prefetch_device=None,
):
    """Wrap iterable in AsyncPrefetchIterator when enabled."""
    if not enabled:
        if cuda_prefetch_device is not None:
            raise ValueError("the dedicated prefetch stream requires async prefetch")
        return iterable
    return AsyncPrefetchIterator(
        iterable,
        max_prefetch=max_prefetch,
        name=name,
        cuda_prefetch_device=cuda_prefetch_device,
    )


def async_prefetch_stats(iterable):
    """Expose queue diagnostics without changing the normal loader contract."""
    if isinstance(iterable, AsyncPrefetchIterator):
        return iterable.stats()
    return {
        "enabled": False,
        "queue_capacity": 0,
        "queue_size": 0,
        "queue_utilization": 0.0,
        "queue_utilization_mean": 0.0,
        "produced_count": 0,
        "consumed_count": 0,
        "producer_block_sec": 0.0,
        "consumer_wait_sec": 0.0,
    }


def _normalize_compact_weighted_inputs(
    parquet_paths,
    parquet_path_weights,
    data_order_seed,
):
    """Validate and canonicalize the sole supported raw-data order."""
    if parquet_paths is None or isinstance(parquet_paths, (str, bytes)):
        raise ValueError(
            f"{_DATA_ORDER_ALGORITHM} requires explicit parquet_paths. "
            "Start a new training lineage."
        )
    normalized_paths = [str(Path(path).resolve()) for path in parquet_paths]
    if not normalized_paths or len(set(normalized_paths)) != len(normalized_paths):
        raise ValueError(
            "parquet_paths must be explicit, non-empty, and duplicate-free. "
            "Start a new training lineage."
        )
    if parquet_path_weights is None or isinstance(
        parquet_path_weights,
        (str, bytes),
    ):
        raise ValueError(
            f"{_DATA_ORDER_ALGORITHM} requires explicit parquet_path_weights. "
            "Start a new training lineage."
        )
    normalized_weights = list(parquet_path_weights)
    if len(normalized_weights) != len(normalized_paths) or any(
        isinstance(weight, bool) or not isinstance(weight, int) or not 1 <= weight <= 1000
        for weight in normalized_weights
    ):
        raise ValueError(
            "parquet_path_weights must contain one integer in [1, 1000] "
            "per explicit path. Start a new training lineage."
        )
    if isinstance(data_order_seed, bool) or not isinstance(data_order_seed, int):
        raise ValueError(
            f"{_DATA_ORDER_ALGORITHM} requires an explicit integer "
            "data_order_seed. Start a new training lineage."
        )
    return normalized_paths, normalized_weights, data_order_seed


def _document_batches(
    split,
    resume_state_dict,
    tokenizer_batch_size,
    *,
    parquet_paths,
    parquet_path_weights,
    file_contracts=None,
    directory_contract=None,
    data_order_seed,
    read_stats=None,
):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    The only supported order is ``compact_weighted_feistel_v1`` over an
    explicit path/weight vector. Resume accepts only its exact global cursor.
    """
    _ddp, ddp_rank, _ddp_local_rank, ddp_world_size = get_dist_info()
    column_name = "text"
    if read_stats is None:
        read_stats = _parquet_read_counters()

    file_contracts = file_contracts or {}
    verified_signatures = {
        path: contract.get("signature")
        for path, contract in file_contracts.items()
        if contract.get("signature") is not None
    }
    directory_signature = _verify_directory_contract(directory_contract, None)

    if resume_state_dict is None:
        resume_pq_idx = None
        resume_rg_idx = None
        resume_global_position = None
        resume_epoch = 1
    else:
        resume_pq_idx = resume_state_dict["pq_idx"]
        resume_rg_idx = resume_state_dict["rg_idx"]
        resume_global_position = resume_state_dict["global_rg_position"]
        resume_epoch = resume_state_dict["epoch"]
    global_data_units = []
    cumulative_weights = []
    weighted_unit_count = 0
    for pq_idx, (filepath, path_weight) in enumerate(
        zip(parquet_paths, parquet_path_weights, strict=True)
    ):
        directory_signature = _verify_directory_contract(directory_contract, directory_signature)
        contract = file_contracts.get(filepath)
        if contract is not None:
            _verify_file_contract(filepath, contract, verified_signatures)
        parquet_file = pq.ParquetFile(filepath)
        try:
            for rg_idx in range(parquet_file.num_row_groups):
                row_count = parquet_file.metadata.row_group(rg_idx).num_rows
                for start in range(0, row_count, tokenizer_batch_size):
                    unit = (
                        pq_idx,
                        rg_idx,
                        start,
                        min(start + tokenizer_batch_size, row_count),
                    )
                    global_data_units.append(unit)
                    weighted_unit_count += path_weight
                    cumulative_weights.append(weighted_unit_count)
        finally:
            parquet_file.close()
    if weighted_unit_count == 0:
        raise ValueError(f"{split} has no valid documents: the Parquet files contain no rows")
    if weighted_unit_count < ddp_world_size:
        raise ValueError(
            f"{split} has only {weighted_unit_count} weighted row batches "
            f"for world_size={ddp_world_size}; "
            "add data or reduce world size"
        )
    global_data_units = tuple(global_data_units)
    cumulative_weights = tuple(cumulative_weights)

    # Pad at most world_size-1 leading row batches so every rank receives the
    # same number of raw batches per epoch, before filtering.
    groups_per_rank = (weighted_unit_count + ddp_world_size - 1) // ddp_world_size
    padded_group_count = groups_per_rank * ddp_world_size

    def schedule_for_epoch(epoch):
        return _CompactWeightedSchedule(
            global_data_units,
            cumulative_weights,
            weighted_unit_count,
            padded_group_count,
            data_order_seed=data_order_seed,
            epoch=epoch,
        )

    schedule = schedule_for_epoch(resume_epoch)

    if resume_global_position is not None:
        if resume_global_position >= padded_group_count:
            raise ValueError(
                "invalid compact weighted global resume position for this DDP rank. "
                "Start a new training lineage."
            )
        scheduled_pq_idx, scheduled_rg_idx = schedule[resume_global_position][:2]
        if (scheduled_pq_idx, scheduled_rg_idx) != (
            resume_pq_idx,
            resume_rg_idx,
        ):
            raise ValueError(
                "saved upstream cursor disagrees with "
                f"{_DATA_ORDER_ALGORITHM}; start a new training lineage."
            )

    epoch = resume_epoch
    start_position = (
        ddp_rank if resume_global_position is None else resume_global_position + ddp_world_size
    )
    if start_position >= padded_group_count:
        epoch += 1
        start_position = ddp_rank
        schedule = schedule_for_epoch(epoch)

    cached_row_group_key = None
    cached_row_group = None
    cached_parquet_idx = None
    cached_parquet_file = None
    try:
        while True:  # iterate infinitely (multi-epoch)
            valid_before_epoch = read_stats["valid_documents"]
            complete_epoch = start_position == ddp_rank
            for global_position in range(start_position, padded_group_count, ddp_world_size):
                pq_idx, rg_idx, row_start, row_stop = schedule[global_position]
                filepath = parquet_paths[pq_idx]
                contract = file_contracts.get(filepath)
                directory_signature = _verify_directory_contract(
                    directory_contract, directory_signature
                )
                before_read_signature = None
                if contract is not None:
                    before_read_signature = _verify_file_contract(
                        filepath, contract, verified_signatures
                    )
                if cached_parquet_idx != pq_idx:
                    if cached_parquet_file is not None:
                        cached_parquet_file.close()
                    cached_parquet_file = pq.ParquetFile(filepath)
                    cached_parquet_idx = pq_idx
                    cached_row_group_key = None
                    cached_row_group = None
                row_group_key = (pq_idx, rg_idx)
                if cached_row_group_key != row_group_key:
                    if cached_parquet_file is None:
                        raise RuntimeError("Parquet cache has an index without an open file")
                    cached_row_group = cached_parquet_file.read_row_group(rg_idx, columns=["text"])
                    cached_row_group_key = row_group_key
                rg = cached_row_group
                if rg is None:
                    raise RuntimeError("Parquet row-group cache did not produce a table")
                if contract is not None:
                    try:
                        after_read_signature = _stat_signature(os.stat(filepath))
                    except FileNotFoundError as exc:
                        raise RuntimeError(
                            f"validated parquet shard disappeared while reading: {filepath}"
                        ) from exc
                    if after_read_signature != before_read_signature:
                        _verify_file_contract(filepath, contract, verified_signatures)
                        raise RuntimeError(
                            f"validated parquet shard changed while reading row group: {filepath}"
                        )
                if column_name not in rg.schema.names:
                    raise ValueError(
                        f"{filepath} row_group={rg_idx} must contain column {column_name!r}, "
                        f"got {rg.schema.names}"
                    )
                source_rows = (
                    rg.column(column_name)
                    .slice(
                        row_start,
                        row_stop - row_start,
                    )
                    .to_pylist()
                )
                read_stats["source_rows"] += len(source_rows)
                batch = []
                for row_index, text in enumerate(source_rows, start=row_start):
                    if text is None:
                        read_stats["skipped_null"] += 1
                    elif not isinstance(text, str):
                        read_stats["invalid_type"] += 1
                        file_row_index = row_index + sum(
                            cached_parquet_file.metadata.row_group(index).num_rows
                            for index in range(rg_idx)
                        )
                        raise TypeError(
                            f"{filepath} row_group={rg_idx} row_index={row_index} "
                            f"file_row_index={file_row_index} (zero-based): expected str or None, "
                            f"got {type(text).__name__}; parquet_read_stats={read_stats}"
                        )
                    elif not text:
                        read_stats["skipped_empty"] += 1
                    elif not text.strip():
                        read_stats["skipped_whitespace"] += 1
                    else:
                        batch.append(text)
                        read_stats["valid_documents"] += 1
                if not batch:
                    read_stats["empty_batch_count"] += 1
                    continue
                yield (
                    batch,
                    (
                        pq_idx,
                        rg_idx,
                        epoch,
                        global_position,
                    ),
                )
            # A resumed suffix can be empty even if the earlier part of its epoch was valid.
            if complete_epoch and read_stats["valid_documents"] == valid_before_epoch:
                raise ValueError(
                    f"{split} epoch {epoch} has no valid documents on rank "
                    f"{ddp_rank}/{ddp_world_size}; parquet_read_stats={read_stats}"
                )
            epoch += 1
            start_position = ddp_rank
            schedule = schedule_for_epoch(epoch)
    finally:
        if cached_parquet_file is not None:
            cached_parquet_file.close()


class _PackingBuffer:
    """Index lengths while keeping the checkpoint and equal-length order intact."""

    def __init__(self, documents=()):
        self.documents = list(documents)
        self._lengths = [len(document) for document in self.documents]
        self._sorted_lengths = sorted(self._lengths)

    def __len__(self):
        return len(self.documents)

    def append(self, document):
        length = len(document)
        self.documents.append(document)
        self._lengths.append(length)
        insort_right(self._sorted_lengths, length)

    def prepend(self, document):
        length = len(document)
        self.documents.insert(0, document)
        self._lengths.insert(0, length)
        insort_right(self._sorted_lengths, length)

    def pop_best_fit(self, capacity):
        # Largest length that fits, or the shortest document to crop next.
        sorted_index = max(0, bisect_right(self._sorted_lengths, capacity) - 1)
        length = self._sorted_lengths.pop(sorted_index)
        # For either policy the first document of this length wins. list.index
        # searches lengths in C; Python need not visit every buffered document.
        index = self._lengths.index(length)
        self._lengths.pop(index)
        return index, self.documents.pop(index)


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer,
    B,
    T,
    split,
    tokenizer_threads=4,
    tokenizer_batch_size=128,
    device="cuda",
    resume_state_dict=None,
    buffer_size=1000,
    crop_policy="carry_remainder",
    data_dir=None,
    parquet_paths=None,
    parquet_path_weights=None,
    file_contracts=None,
    directory_contract=None,
    data_order_seed=None,
    parquet_components=None,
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
    - Default policy retains overflow suffixes and prefixes them with BOS

    State is always an exact bounded snapshot. Historical replay state and
    implicit/unshuffled data order are intentionally unsupported.
    """
    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")
    for name, value, minimum in (
        ("B", B, 1),
        ("T", T, 2),
        ("buffer_size", buffer_size, 1),
        ("tokenizer_threads", tokenizer_threads, 1),
        ("tokenizer_batch_size", tokenizer_batch_size, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            comparator = "positive" if minimum == 1 else f">= {minimum}"
            raise ValueError(f"{name} must be {comparator}")
    if crop_policy not in {"shortest", "carry_remainder"}:
        raise ValueError("crop_policy must be 'shortest' or 'carry_remainder'")
    row_capacity = T + 1
    _ddp, ddp_rank, _local_rank, ddp_world_size = get_dist_info()
    bos_token = tokenizer.get_bos_token_id()
    if isinstance(bos_token, bool) or not isinstance(bos_token, int) or bos_token < 0:
        raise ValueError("exact snapshot resume requires a non-negative integer BOS token id")
    parquet_paths, parquet_path_weights, data_order_seed = _normalize_compact_weighted_inputs(
        parquet_paths,
        parquet_path_weights,
        data_order_seed,
    )
    if parquet_components is not None and set(parquet_components) != set(parquet_paths or ()):
        raise ValueError("component attribution requires a label for every explicit shard")
    resume_contract = {
        "schema": EXACT_RESUME_CONTRACT_SCHEMA,
        "split": split,
        "input_format": "raw_text_parquet",
        "batch_size": B,
        "sequence_len": T,
        "buffer_size": buffer_size,
        "crop_policy": crop_policy,
        "tokenizer_batch_size": tokenizer_batch_size,
        "world_size": ddp_world_size,
        "data_order_seed": data_order_seed,
        "data_order_algorithm": _DATA_ORDER_ALGORITHM,
        "parquet_path_weights": parquet_path_weights,
        "rank": ddp_rank,
        "tokenizer_threads": tokenizer_threads,
        "bos_token_id": bos_token,
        "data_dir": (str(Path(data_dir).resolve()) if data_dir is not None else None),
        "parquet_paths": parquet_paths,
    }
    restored_snapshot = (
        None
        if resume_state_dict is None
        else restore_exact_snapshot_state(
            resume_state_dict,
            expected_contract=resume_contract,
            bos_token_id=bos_token,
        )
    )
    upstream_resume_cursor = (
        restored_snapshot["upstream_cursor"] if restored_snapshot is not None else None
    )
    counter_state = restored_snapshot["counters"] if restored_snapshot is not None else None
    read_stats = _parquet_read_counters(
        None if resume_state_dict is None else resume_state_dict.get("parquet_read_stats")
    )
    batches = _document_batches(
        split,
        upstream_resume_cursor,
        tokenizer_batch_size,
        parquet_paths=parquet_paths,
        parquet_path_weights=parquet_path_weights,
        file_contracts=file_contracts,
        directory_contract=directory_contract,
        data_order_seed=data_order_seed,
        read_stats=read_stats,
    )
    doc_buffer = _PackingBuffer(restored_snapshot["doc_buffer"] if restored_snapshot is not None else ())
    # An old snapshot cannot identify its carried fragments. Keep its original
    # supervision rules for exact resume, including for future snapshots.
    saved_flags = None if restored_snapshot is None else restored_snapshot["overlap_flags"]
    mask_carried_overlap = crop_policy == "carry_remainder" and (
        restored_snapshot is None or saved_flags is not None
    )
    overlap_flags = list(saved_flags) if saved_flags is not None else [False] * len(doc_buffer)
    if restored_snapshot is not None:
        restored_cursor = restored_snapshot["upstream_cursor"]
        pq_idx = restored_cursor["pq_idx"]
        rg_idx = restored_cursor["rg_idx"]
        epoch = restored_cursor["epoch"]
        global_rg_position = restored_cursor["global_rg_position"]
    else:
        pq_idx, rg_idx, epoch, global_rg_position = 0, 0, 1, None
    loaded_tokens = counter_state.get("loaded_tokens", 0) if counter_state is not None else 0
    trained_tokens = counter_state.get("trained_tokens", 0) if counter_state is not None else 0
    cropped_tokens = counter_state.get("cropped_tokens", 0) if counter_state is not None else 0
    inserted_bos_tokens = (
        counter_state.get("inserted_bos_tokens", 0) if counter_state is not None else 0
    )
    source_batches_read = (
        counter_state.get("source_batches_read", 0) if counter_state is not None else 0
    )
    documents_loaded = counter_state.get("documents_loaded", 0) if counter_state is not None else 0
    yield_index = restored_snapshot["yield_index"] if restored_snapshot is not None else 0

    component_labels = []
    component_targets = {}
    unattributed_targets = 0
    historical_nominal_tokens = trained_tokens
    if parquet_components is not None:
        saved_components = (resume_state_dict or {}).get("component_attribution")
        if saved_components is None:
            component_labels = [None] * len(doc_buffer)
        else:
            component_labels = list(saved_components["buffer_labels"])
            component_targets = dict(saved_components["target_tokens"])
            unattributed_targets = saved_components["unattributed_targets"]
            historical_nominal_tokens = saved_components["historical_nominal_tokens"]
            valid_labels = set(parquet_components.values())
            if (
                len(component_labels) != len(doc_buffer)
                or any(label is not None and label not in valid_labels for label in component_labels)
                or not set(component_targets) <= valid_labels
                or any(type(value) is not int or value < 0 for value in (
                    *component_targets.values(), unattributed_targets, historical_nominal_tokens,
                ))
                or sum(component_targets.values()) + unattributed_targets + historical_nominal_tokens
                > trained_tokens
            ):
                raise ValueError("invalid component attribution in dataloader checkpoint")

    def count_component_targets(label, start, length, masked_overlap):
        nonlocal unattributed_targets
        targets = length - int(start == 0) - int(masked_overlap and length > 1)
        if label is None:
            unattributed_targets += targets
        else:
            component_targets[label] = component_targets.get(label, 0) + targets

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch, global_rg_position, loaded_tokens
        nonlocal source_batches_read, documents_loaded
        doc_batch, (pq_idx, rg_idx, epoch, global_rg_position) = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        token_lists = list(token_lists)
        if len(token_lists) != len(doc_batch):
            raise ValueError(
                "tokenizer returned a different document count in exact snapshot mode: "
                f"input={len(doc_batch)}, output={len(token_lists)}"
            )
        source_batches_read += 1
        documents_loaded += len(token_lists)
        for document_index, tokens in enumerate(token_lists):
            tokens = freeze_token_document(
                tokens,
                bos_token_id=bos_token,
                source=f"tokenizer batch document {document_index}",
            )
            loaded_tokens += len(tokens)
            doc_buffer.append(tokens)
            overlap_flags.append(False)
            if parquet_components is not None:
                component_labels.append(parquet_components[parquet_paths[pq_idx]])

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    device_type = getattr(device, "type", str(device))
    use_cuda = device_type == "cuda"
    row_buffer = torch.empty(
        (B, row_capacity), dtype=torch.long
    )  # for building rows without creating Python lists
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)  # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)  # on-device buffer
    copy_finished = torch.cuda.Event() if use_cuda else None
    cpu_inputs = cpu_buffer[: B * T].view(
        B, T
    )  # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T :].view(B, T)
    inputs = gpu_buffer[: B * T].view(B, T)
    targets = gpu_buffer[B * T :].view(B, T)

    while True:
        masked_targets = []
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                doc_index, doc = doc_buffer.pop_best_fit(remaining)
                doc_len = len(doc)
                carried = overlap_flags.pop(doc_index)
                if doc_len <= remaining:
                    if carried:
                        masked_targets.append((row_idx, pos))
                    if parquet_components is not None:
                        count_component_targets(component_labels.pop(doc_index), pos, doc_len, carried)
                    row_buffer[row_idx, pos : pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    if parquet_components is not None:
                        component = component_labels.pop(doc_index)
                        count_component_targets(component, pos, remaining, carried)
                    if carried and remaining > 1:
                        masked_targets.append((row_idx, pos))
                    row_buffer[row_idx, pos : pos + remaining] = torch.tensor(
                        doc[:remaining], dtype=torch.long
                    )
                    if crop_policy == "carry_remainder" and len(doc) > remaining:
                        if parquet_components is not None:
                            component_labels.insert(0, component)
                        # Retain the preceding token so it can predict the first
                        # new token. Its synthetic BOS predecessor is masked.
                        if remaining == 1 and doc[0] == bos_token:
                            # Only BOS was consumed. Requeue the original
                            # document; prepending another BOS would fabricate
                            # a BOS -> BOS training transition.
                            doc_buffer.prepend(doc)
                            overlap_flags.insert(0, carried)
                        else:
                            remainder = [bos_token, doc[remaining - 1], *doc[remaining:]]
                            doc_buffer.prepend(tuple(remainder))
                            overlap_flags.insert(0, mask_carried_overlap)
                            inserted_bos_tokens += 1
                    else:
                        cropped_tokens += max(0, len(doc) - remaining)
                    pos += remaining

        # Copy to pinned CPU buffer, then single HtoD transfer
        if copy_finished is not None:
            # CPU stores are not ordered by the CUDA stream. Finish the
            # previous DMA from this pinned buffer before overwriting it.
            copy_finished.synchronize()
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        for row_idx, target_idx in masked_targets:
            cpu_targets[row_idx, target_idx] = -1

        batch_trained_tokens = B * T
        trained_tokens += batch_trained_tokens
        yield_index += 1
        if global_rg_position is None:
            raise RuntimeError(
                "exact snapshot packer produced a batch before reading an upstream cursor"
            )
        state_dict = build_exact_snapshot_state(
            resume_contract=resume_contract,
            upstream_cursor={
                "pq_idx": pq_idx,
                "rg_idx": rg_idx,
                "global_rg_position": global_rg_position,
                "epoch": epoch,
            },
            doc_buffer=doc_buffer.documents,
            overlap_flags=overlap_flags if mask_carried_overlap else None,
            yield_index=yield_index,
            counters={
                "loaded_tokens": loaded_tokens,
                "trained_tokens": trained_tokens,
                "cropped_tokens": cropped_tokens,
                "inserted_bos_tokens": inserted_bos_tokens,
                "source_batches_read": source_batches_read,
                "documents_loaded": documents_loaded,
            },
        )

        # Optional diagnostics are independent of the exact resume contract.
        state_dict["parquet_read_stats"] = read_stats.copy()
        if parquet_components is not None:
            state_dict["component_attribution"] = {
                "buffer_labels": list(component_labels),
                "target_tokens": dict(component_targets),
                "unattributed_targets": unattributed_targets,
                "historical_nominal_tokens": historical_nominal_tokens,
            }

        # Single HtoD copy into persistent GPU buffer and yield
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        if copy_finished is not None:
            copy_finished.record(torch.cuda.current_stream(gpu_buffer.device))
        yield inputs, targets, state_dict


def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, _state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(
        *args, **kwargs
    ):
        yield inputs, targets
