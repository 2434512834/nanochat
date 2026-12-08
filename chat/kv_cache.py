"""Repo-native building blocks for paged and prefix KV caches.

This module intentionally coexists with :class:`chat.engine.KVCache`:
the fixed-batch Engine uses its dense cache, while
:class:`chat.continuous_batching.ContinuousBatchingEngine` consumes this
paged allocation and ownership layer:

* ``KVPagePool`` owns a fixed number of physical K/V blocks.
* ``PagedKVHandle`` owns one request's logical page table and append position.
* ``PrefixKVCache`` keeps exact token prefixes in an LRU and shares pages.
The paged tensors use FA3's physical layout per layer:
``(num_pages, page_size, num_kv_heads, head_dim)``. A request can export those
blocks together with ``page_table`` and ``cache_seqlens`` through
``PagedKVBatchView``. Allocation metadata is Python-side and is not
thread-safe; serving schedulers must serialize mutations of a pool.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import count

import torch

__all__ = [
    "AppendReservation",
    "KVPagePool",
    "PagePoolExhausted",
    "PagedKernelView",
    "PagedKVBatchView",
    "PagedKVHandle",
    "PrefixKVCache",
    "PrefixMatch",
]


class PagePoolExhausted(RuntimeError):
    """Raised when a fixed KV page pool cannot satisfy an allocation."""


def _require_positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _normalise_tokens(tokens):
    result = tuple(tokens)
    if any(isinstance(token, bool) or not isinstance(token, int) for token in result):
        raise TypeError("prefix tokens must be integers")
    return result


def _normalise_cache_namespace(cache_namespace):
    if cache_namespace is None:
        return "default:"
    if isinstance(cache_namespace, str):
        if not cache_namespace.strip():
            raise ValueError("prefix cache namespace must be non-empty")
        return f"str:{cache_namespace}"
    try:
        serialized = json.dumps(
            cache_namespace,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("prefix cache namespace must be JSON-serializable") from exc
    return f"json:{serialized}"


@dataclass(frozen=True)
class AppendReservation:
    """Logical token range reserved for one request append transaction."""

    start_pos: int
    num_tokens: int


@dataclass
class _PendingAppend:
    reservation: AppendReservation
    old_page_ids: tuple[int, ...]
    written_layers: set[int] = field(default_factory=set)


@dataclass(frozen=True)
class PagedKernelView:
    """Arguments shared with one FA3 paged KV-cache call."""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    page_table: torch.Tensor
    cache_seqlens: torch.Tensor

    def as_kwargs(self):
        return {
            "k_cache": self.k_cache,
            "v_cache": self.v_cache,
            "page_table": self.page_table,
            "cache_seqlens": self.cache_seqlens,
        }


class KVPagePool:
    """Fixed-size physical K/V page pool shared by multiple requests.

    A page id names the same token range in every layer. One reference is held
    for each request or prefix snapshot that owns the page table entry.
    """

    def __init__(
        self,
        *,
        num_layers,
        num_pages,
        page_size,
        num_kv_heads,
        head_dim,
        device="cpu",
        dtype=torch.float32,
        clear_on_allocate=True,
    ):
        for name, value in (
            ("num_layers", num_layers),
            ("num_pages", num_pages),
            ("page_size", page_size),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
        ):
            _require_positive_int(name, value)

        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise TypeError(f"dtype must be a floating-point torch.dtype, got {dtype!r}")

        self.num_layers = num_layers
        self.num_pages = num_pages
        self.page_size = page_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        if not isinstance(clear_on_allocate, bool):
            raise TypeError("clear_on_allocate must be a bool")
        self.clear_on_allocate = clear_on_allocate
        self.compute_dtype = dtype
        shape = (num_layers, num_pages, page_size, num_kv_heads, head_dim)
        # Scheduler threads can mutate this storage outside the caller's
        # thread-local inference mode, including when they clear reused pages.
        with torch.inference_mode(False):
            self.k_blocks = torch.empty(shape, device=device, dtype=dtype)
            self.v_blocks = torch.empty(shape, device=device, dtype=dtype)
        self._refcounts = [0] * num_pages
        # Reversed so that the first allocation is page 0 and diagnostics are stable.
        self._free_pages = list(range(num_pages - 1, -1, -1))
        self._request_ids = count()

    @property
    def device(self):
        return self.k_blocks.device

    @property
    def dtype(self):
        return self.k_blocks.dtype

    @property
    def storage_nbytes(self):
        return (
            self.k_blocks.numel() * self.k_blocks.element_size()
            + self.v_blocks.numel() * self.v_blocks.element_size()
        )

    @property
    def scale_nbytes(self):
        return 0

    @property
    def available_pages(self):
        return len(self._free_pages)

    @property
    def allocated_pages(self):
        return self.num_pages - self.available_pages

    def _validate_page_id(self, page_id):
        if isinstance(page_id, bool) or not isinstance(page_id, int):
            raise TypeError(f"page_id must be an integer, got {page_id!r}")
        if not 0 <= page_id < self.num_pages:
            raise IndexError(f"page_id {page_id} is outside [0, {self.num_pages})")

    def page_refcount(self, page_id):
        self._validate_page_id(page_id)
        return self._refcounts[page_id]

    @torch.no_grad()
    def allocate_page(self):
        if not self._free_pages:
            raise PagePoolExhausted(
                f"KV page pool exhausted: {self.num_pages} pages of {self.page_size} tokens are in use"
            )
        page_id = self._free_pages.pop()
        if self._refcounts[page_id] != 0:
            raise RuntimeError(f"free-list corruption for page {page_id}")
        self._refcounts[page_id] = 1
        try:
            if self.clear_on_allocate:
                self.k_blocks[:, page_id].zero_()
                self.v_blocks[:, page_id].zero_()
        except Exception:
            # Allocation is transactional even when a device clear fails. A
            # poisoned page must never disappear from both the free list and
            # live ownership accounting.
            self._refcounts[page_id] = 0
            self._free_pages.append(page_id)
            raise
        return page_id

    def retain_page(self, page_id):
        self._validate_page_id(page_id)
        if self._refcounts[page_id] <= 0:
            raise RuntimeError(f"cannot retain free page {page_id}")
        self._refcounts[page_id] += 1

    def release_page(self, page_id):
        self._validate_page_id(page_id)
        refcount = self._refcounts[page_id]
        if refcount <= 0:
            raise RuntimeError(f"cannot release free page {page_id}")
        refcount -= 1
        self._refcounts[page_id] = refcount
        if refcount == 0:
            self._free_pages.append(page_id)

    @torch.no_grad()
    def clone_page(self, page_id):
        self._validate_page_id(page_id)
        if self._refcounts[page_id] <= 0:
            raise RuntimeError(f"cannot clone free page {page_id}")
        clone_id = self.allocate_page()
        try:
            self.k_blocks[:, clone_id].copy_(self.k_blocks[:, page_id])
            self.v_blocks[:, clone_id].copy_(self.v_blocks[:, page_id])
        except Exception:
            self.release_page(clone_id)
            raise
        return clone_id

    def physical_blocks(self, layer_idx):
        self._validate_layer(layer_idx)
        return self.k_blocks[layer_idx], self.v_blocks[layer_idx]

    def _validate_layer(self, layer_idx):
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise TypeError(f"layer_idx must be an integer, got {layer_idx!r}")
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} is outside [0, {self.num_layers})")

    def new_request(self, request_id=None):
        if request_id is None:
            request_id = f"request-{next(self._request_ids)}"
        return PagedKVHandle(self, request_id=request_id)

    def _spawn_request(self, page_ids, length, request_id=None):
        page_ids = tuple(page_ids)
        expected_pages = math.ceil(length / self.page_size) if length else 0
        if len(page_ids) != expected_pages:
            raise ValueError(
                f"length {length} requires {expected_pages} pages, got {len(page_ids)}"
            )
        retained = []
        try:
            for page_id in page_ids:
                self.retain_page(page_id)
                retained.append(page_id)
            if request_id is None:
                request_id = f"request-{next(self._request_ids)}"
            return PagedKVHandle(
                self,
                request_id=request_id,
                page_ids=page_ids,
                length=length,
            )
        except Exception:
            for page_id in reversed(retained):
                self.release_page(page_id)
            raise


class PagedKVHandle:
    """One request's logical page table and append lifecycle."""

    def __init__(self, pool, *, request_id, page_ids=(), length=0):
        self.pool = pool
        self.request_id = request_id
        self._page_ids = list(page_ids)
        self.length = int(length)
        self._pending: _PendingAppend | None = None
        self.closed = False

    @property
    def page_ids(self):
        return tuple(self._page_ids)

    @property
    def pending(self):
        return None if self._pending is None else self._pending.reservation

    def _ensure_open(self):
        if self.closed:
            raise RuntimeError(f"request {self.request_id!r} is closed")

    def _ensure_idle(self):
        self._ensure_open()
        if self._pending is not None:
            raise RuntimeError(f"request {self.request_id!r} already has a pending append")

    def prepare_append(self, num_tokens):
        """Reserve writable pages without advancing ``cache_seqlens``.

        For an external FA3 write, call this once, export ``kernel_view`` for
        every layer, call ``mark_layer_written`` after each kernel invocation,
        and finally call ``commit_append``.
        """
        self._ensure_idle()
        _require_positive_int("num_tokens", num_tokens)

        old_page_ids = tuple(self._page_ids)
        target_length = self.length + num_tokens
        target_pages = math.ceil(target_length / self.pool.page_size)
        new_pages = target_pages - len(self._page_ids)
        needs_cow = bool(
            self._page_ids
            and self.length % self.pool.page_size
            and self.pool.page_refcount(self._page_ids[-1]) > 1
        )
        pages_needed = new_pages + int(needs_cow)
        if pages_needed > self.pool.available_pages:
            raise PagePoolExhausted(
                f"request {self.request_id!r} needs {pages_needed} pages, "
                f"but only {self.pool.available_pages} are free"
            )

        candidate_page_ids = list(old_page_ids)
        acquired_pages = []
        released_shared_page = None
        try:
            if needs_cow:
                shared_page = candidate_page_ids[-1]
                private_page = self.pool.clone_page(shared_page)
                acquired_pages.append(private_page)
                candidate_page_ids[-1] = private_page
            for _ in range(new_pages):
                page_id = self.pool.allocate_page()
                acquired_pages.append(page_id)
                candidate_page_ids.append(page_id)

            # Publish ownership only after every allocation succeeds. Until
            # this point the handle still owns its original shared page, so a
            # mid-allocation failure can release candidates without rebuilding
            # externally visible state.
            if needs_cow:
                released_shared_page = old_page_ids[-1]
                self.pool.release_page(released_shared_page)
            self._page_ids = candidate_page_ids
            reservation = AppendReservation(start_pos=self.length, num_tokens=num_tokens)
            self._pending = _PendingAppend(reservation=reservation, old_page_ids=old_page_ids)
            return reservation
        except Exception:
            if released_shared_page is not None:
                self.pool.retain_page(released_shared_page)
            for page_id in reversed(acquired_pages):
                self.pool.release_page(page_id)
            self._page_ids = list(old_page_ids)
            self._pending = None
            raise

    def _normalise_layer_tensor(self, tensor, name):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if self._pending is None:
            raise RuntimeError(f"{name} cannot be normalized without a pending append")
        if tensor.ndim == 4:
            if tensor.size(0) != 1:
                raise ValueError(f"{name} batch dimension must be 1 for a request handle")
            tensor = tensor[0]
        expected = (
            self._pending.reservation.num_tokens,
            self.pool.num_kv_heads,
            self.pool.head_dim,
        )
        if tensor.ndim != 3 or tuple(tensor.shape) != expected:
            raise ValueError(
                f"{name} must have shape {expected} or (1, {expected}), got {tuple(tensor.shape)}"
            )
        if tensor.device != self.pool.device:
            raise ValueError(
                f"{name} device {tensor.device} does not match pool device {self.pool.device}"
            )
        expected_dtype = self.pool.dtype
        if tensor.dtype != expected_dtype:
            raise ValueError(
                f"{name} dtype {tensor.dtype} does not match pool compute dtype {expected_dtype}"
            )
        return tensor

    @torch.no_grad()
    def write_layer(self, layer_idx, keys, values):
        """Write one layer for the current reservation and mark it complete."""
        self._ensure_open()
        if self._pending is None:
            raise RuntimeError("write_layer requires prepare_append first")
        self.pool._validate_layer(layer_idx)
        if layer_idx in self._pending.written_layers:
            raise RuntimeError(f"layer {layer_idx} was already written for this append")
        keys = self._normalise_layer_tensor(keys, "keys")
        values = self._normalise_layer_tensor(values, "values")

        src_pos = 0
        logical_pos = self._pending.reservation.start_pos
        remaining = self._pending.reservation.num_tokens
        while remaining:
            logical_page = logical_pos // self.pool.page_size
            page_offset = logical_pos % self.pool.page_size
            chunk = min(remaining, self.pool.page_size - page_offset)
            page_id = self._page_ids[logical_page]
            key_slice = keys[src_pos : src_pos + chunk]
            value_slice = values[src_pos : src_pos + chunk]
            self.pool.k_blocks[layer_idx, page_id, page_offset : page_offset + chunk].copy_(
                key_slice
            )
            self.pool.v_blocks[layer_idx, page_id, page_offset : page_offset + chunk].copy_(
                value_slice
            )
            logical_pos += chunk
            src_pos += chunk
            remaining -= chunk
        self.mark_layer_written(layer_idx)

    def mark_layer_written(self, layer_idx):
        """Mark a layer written by an external paged-attention kernel."""
        self._ensure_open()
        if self._pending is None:
            raise RuntimeError("mark_layer_written requires prepare_append first")
        self.pool._validate_layer(layer_idx)
        if layer_idx in self._pending.written_layers:
            raise RuntimeError(f"layer {layer_idx} was already written for this append")
        self._pending.written_layers.add(layer_idx)

    def _validate_commit_append(self):
        self._ensure_open()
        if self._pending is None:
            raise RuntimeError("commit_append requires prepare_append first")
        missing = set(range(self.pool.num_layers)) - self._pending.written_layers
        if missing:
            raise RuntimeError(f"cannot commit append; layers not written: {sorted(missing)}")
        reservation = self._pending.reservation
        return reservation.start_pos + reservation.num_tokens

    def _commit_append_prevalidated(self, next_length):
        """Publish a commit after every fallible batch operation has finished."""
        self.length = next_length
        self._pending = None
        return self.length

    def commit_append(self):
        next_length = self._validate_commit_append()
        return self._commit_append_prevalidated(next_length)

    def abort_append(self):
        """Roll back page allocation/COW for the active append transaction."""
        self._ensure_open()
        if self._pending is None:
            return
        old_page_ids = self._pending.old_page_ids
        current_page_ids = tuple(self._page_ids)
        # Restore ownership before releasing current pages so a COW source page
        # cannot transiently become free.
        for page_id in old_page_ids:
            self.pool.retain_page(page_id)
        for page_id in current_page_ids:
            self.pool.release_page(page_id)
        self._page_ids = list(old_page_ids)
        self._pending = None

    def _normalise_all_layers(self, tensor, name):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        expected_tail = (self.pool.num_kv_heads, self.pool.head_dim)
        if (
            tensor.ndim != 4
            or tensor.size(0) != self.pool.num_layers
            or tuple(tensor.shape[2:]) != expected_tail
        ):
            raise ValueError(
                f"{name} must have shape (num_layers, tokens, {expected_tail[0]}, {expected_tail[1]}), "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.size(1) <= 0:
            raise ValueError(f"{name} must contain at least one token")
        expected_dtype = self.pool.dtype
        if tensor.device != self.pool.device or tensor.dtype != expected_dtype:
            raise ValueError(
                f"{name} must match pool device={self.pool.device} dtype={expected_dtype}"
            )
        return tensor

    def fork(self, request_id=None):
        """Create a request sharing all currently committed pages."""
        self._ensure_idle()
        return self.pool._spawn_request(
            self._page_ids,
            self.length,
            request_id=request_id,
        )

    def close(self):
        if self.closed:
            return
        if self._pending is not None:
            self.abort_append()
        for page_id in self._page_ids:
            self.pool.release_page(page_id)
        self._page_ids.clear()
        self.closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class PagedKVBatchView:
    """Batch facade for variable-length paged requests.

    This is the integration surface expected by a continuous-decoding Engine.
    It keeps positions as a device tensor for attention while deriving host-side
    maxima from request metadata, so no GPU ``.item()`` synchronization is
    required. The view does not own or close its request handles.
    """

    # Dense-padded ragged queries currently use the correctness-first SDPA
    # adapter. Production packed/varlen IFB needs a dedicated kernel; exposing
    # the status prevents serving metrics from labelling this as a fused path.
    ragged_attention_backend = "sdpa_reference_padded"
    query_metadata_validated_at_update = True

    def __init__(self, handles, *, max_pages=None):
        self.handles = tuple(handles)
        if not self.handles:
            raise ValueError("handles must not be empty")
        self.pool = self.handles[0].pool
        if any(handle.pool is not self.pool for handle in self.handles):
            raise ValueError("all handles must belong to the same KVPagePool")
        for handle in self.handles:
            handle._ensure_idle()
        self.batch_size = len(self.handles)
        self.n_layers = self.pool.num_layers
        self.n_heads = self.pool.num_kv_heads
        self.head_dim = self.pool.head_dim
        self._max_pages = max_pages
        self._prepared_tokens = None
        # ``query_lengths`` is deliberately kept on the host as an immutable
        # tuple for scheduler/control-flow decisions.  The device mirror is
        # consumed by vectorized attention masks without a GPU -> CPU sync.
        # Both are populated only while an append transaction is active.
        self.query_lengths = None
        self.query_lengths_tensor = None
        self._layers_written = set()
        # Metadata is scheduler state, not model data. Keep two reusable device
        # buffers so prepare/abort/commit can publish a complete next snapshot
        # with a reference swap and without allocating tiny tensors per layer or
        # decode step. Non-CPU devices use reusable CPU staging buffers; copies
        # are intentionally blocking because reusing a staging buffer before an
        # asynchronous H2D copy completes would race with the attention kernel.
        self._page_table_capacity = 0
        self._page_table_buffers = ()
        self._page_table_buffer_index = 0
        self._page_table_host = None
        self.page_table = None
        self._cache_seqlens_buffers = tuple(
            torch.empty(
                (self.batch_size,),
                dtype=torch.int32,
                device=self.pool.device,
            )
            for _ in range(2)
        )
        self._cache_seqlens_buffer_index = 0
        self._cache_seqlens_host = (
            None
            if self.pool.device.type == "cpu"
            else torch.empty((self.batch_size,), dtype=torch.int32, device="cpu")
        )
        self.cache_seqlens = self._cache_seqlens_buffers[0]
        self._query_lengths_buffer = torch.empty(
            (self.batch_size,),
            dtype=torch.int32,
            device=self.pool.device,
        )
        self._query_lengths_host = (
            None
            if self.pool.device.type == "cpu"
            else torch.empty((self.batch_size,), dtype=torch.int32, device="cpu")
        )
        self._refresh_metadata()

    @staticmethod
    def _fill_host_vector(buffer, values):
        if buffer.ndim != 1 or buffer.numel() != len(values):
            raise ValueError("metadata vector buffer has the wrong shape")
        for index, value in enumerate(values):
            buffer[index] = int(value)

    def _copy_int32_vector(self, target, values, host_buffer):
        if target.device.type == "cpu":
            self._fill_host_vector(target, values)
            return
        self._fill_host_vector(host_buffer, values)
        target.copy_(host_buffer)

    def _required_page_table_width(self):
        required = max(len(handle.page_ids) for handle in self.handles)
        if self._max_pages is None:
            return max(1, required)
        if (
            isinstance(self._max_pages, bool)
            or not isinstance(self._max_pages, int)
            or self._max_pages < required
        ):
            raise ValueError(f"max_pages must be an integer >= {required}, got {self._max_pages!r}")
        return self._max_pages

    def _ensure_page_table_capacity(self, width):
        if width <= self._page_table_capacity:
            return
        new_buffers = tuple(
            torch.empty(
                (self.batch_size, width),
                dtype=torch.int32,
                device=self.pool.device,
            )
            for _ in range(2)
        )
        new_host = (
            None
            if self.pool.device.type == "cpu"
            else torch.empty(
                (self.batch_size, width),
                dtype=torch.int32,
                device="cpu",
            )
        )
        # Publish the newly allocated buffer set only after every allocation
        # succeeded. _refresh_page_table() will initialize and expose one side.
        self._page_table_buffers = new_buffers
        self._page_table_capacity = width
        self._page_table_buffer_index = 0
        self._page_table_host = new_host

    def _fill_page_table(self, buffer):
        buffer.fill_(-1)
        for row, handle in enumerate(self.handles):
            for column, page_id in enumerate(handle.page_ids):
                buffer[row, column] = int(page_id)

    def _refresh_page_table(self):
        width = self._required_page_table_width()
        self._ensure_page_table_capacity(width)
        target_index = 1 - self._page_table_buffer_index
        target = self._page_table_buffers[target_index]
        if target.device.type == "cpu":
            self._fill_page_table(target)
        else:
            self._fill_page_table(self._page_table_host)
            target.copy_(self._page_table_host)
        self._page_table_buffer_index = target_index
        self.page_table = target

    def _stage_cache_seqlens(self, values):
        target_index = 1 - self._cache_seqlens_buffer_index
        target = self._cache_seqlens_buffers[target_index]
        self._copy_int32_vector(target, values, self._cache_seqlens_host)
        return target_index, target

    def _refresh_metadata(self):
        # Build both snapshots before exposing either one. Stage sequence
        # lengths first because _refresh_page_table() publishes only after its
        # own allocation/copy succeeds; the remaining reference assignments are
        # non-fallible.
        target_index, target = self._stage_cache_seqlens([handle.length for handle in self.handles])
        self._refresh_page_table()
        self._cache_seqlens_buffer_index = target_index
        self.cache_seqlens = target

    def _normalise_query_lengths(self, num_tokens):
        if isinstance(num_tokens, bool):
            raise ValueError(
                f"num_tokens must be a positive integer or per-request sequence, got {num_tokens!r}"
            )
        if isinstance(num_tokens, int):
            _require_positive_int("num_tokens", num_tokens)
            return (num_tokens,) * self.batch_size
        if isinstance(num_tokens, (str, bytes)):
            raise TypeError("num_tokens must be a positive integer or per-request length sequence")
        try:
            lengths = tuple(num_tokens)
        except TypeError as exc:
            raise TypeError(
                "num_tokens must be a positive integer or per-request length sequence"
            ) from exc
        if len(lengths) != self.batch_size:
            raise ValueError(
                f"query length sequence must contain {self.batch_size} entries, got {len(lengths)}"
            )
        for row, length in enumerate(lengths):
            if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
                raise ValueError(f"query_lengths[{row}] must be a positive integer, got {length!r}")
        return lengths

    @property
    def host_query_lengths(self):
        """Active per-request query lengths without a device synchronization."""
        return self.query_lengths

    def prepare_append(self, num_tokens):
        if self._prepared_tokens is not None:
            raise RuntimeError("batch view already has a pending append")
        query_lengths = self._normalise_query_lengths(num_tokens)
        padded_tokens = max(query_lengths)
        prepared = []
        try:
            for handle, query_length in zip(self.handles, query_lengths, strict=False):
                handle.prepare_append(query_length)
                prepared.append(handle)
        except Exception:
            for handle in prepared:
                handle.abort_append()
            raise
        self._prepared_tokens = padded_tokens
        self.query_lengths = query_lengths
        self._layers_written.clear()
        try:
            self._copy_int32_vector(
                self._query_lengths_buffer,
                query_lengths,
                self._query_lengths_host,
            )
            self.query_lengths_tensor = self._query_lengths_buffer
            # Committed lengths do not change during reservation; only the page
            # table needs to publish newly allocated/COW pages.
            self._refresh_page_table()
        except Exception:
            self.abort_append()
            raise

    def active_query_lengths_tensor(self, *, batch_size, padded_length, device):
        """Return metadata already validated and published by prepare_append()."""
        if self.query_lengths is None:
            return None
        if batch_size != self.batch_size:
            raise ValueError(f"query metadata batch size is {self.batch_size}, got {batch_size}")
        if padded_length != self._prepared_tokens:
            raise ValueError(
                f"query width {padded_length} does not match prepared width {self._prepared_tokens}"
            )
        if device != self.pool.device:
            raise ValueError(f"query metadata is on {self.pool.device}, model input is on {device}")
        return self.query_lengths_tensor

    def get_position_ids(self, num_tokens, device=None):
        """Return per-row absolute positions shaped ``(batch, num_tokens)``."""
        _require_positive_int("num_tokens", num_tokens)
        device = self.pool.device if device is None else torch.device(device)
        if self.query_lengths_tensor is not None and num_tokens != self._prepared_tokens:
            raise ValueError(
                f"position width {num_tokens} does not match prepared padded width {self._prepared_tokens}"
            )
        starts = self.cache_seqlens.to(
            device=device, dtype=torch.int64, non_blocking=True,
        ).unsqueeze(1)
        if num_tokens == 1:
            # Every active row has one valid position at its committed length.
            return starts
        offsets = torch.arange(num_tokens, dtype=torch.int64, device=device).unsqueeze(0)
        if self.query_lengths_tensor is None:
            return starts + offsets
        lengths = self.query_lengths_tensor.to(device=device, dtype=torch.int64, non_blocking=True)
        # Padded query slots repeat the final valid position.  This keeps RoPE
        # indexing inside the reservation; attention later masks those slots
        # and zeroes their outputs, so padding can never create cache writes or
        # extend the effective context.
        safe_offsets = torch.minimum(offsets, (lengths - 1).unsqueeze(1))
        return starts + safe_offsets

    def get_max_position(self):
        """Return the largest committed position as a host integer."""
        return max(handle.length for handle in self.handles)

    def get_required_position(self, num_tokens):
        """Return the exclusive RoPE/cache bound required by this forward.

        A padded ragged batch must use each row's real reservation length. The
        legacy ``get_max_position() + T`` formula can falsely exceed the model
        context when the longest existing row is a one-token decode row while
        a shorter row owns the padded-width prefill chunk.
        """
        _require_positive_int("num_tokens", num_tokens)
        if self.query_lengths is None:
            return self.get_max_position() + num_tokens
        if num_tokens != self._prepared_tokens:
            raise ValueError(
                f"required-position width {num_tokens} does not match prepared padded width "
                f"{self._prepared_tokens}"
            )
        return max(
            handle.length + query_length
            for handle, query_length in zip(self.handles, self.query_lengths, strict=False)
        )

    def get_cache_position(self):
        """Return a uniform host position, or ``None`` for ragged batches."""
        positions = {handle.length for handle in self.handles}
        return positions.pop() if len(positions) == 1 else None

    def mark_layer_written(self, layer_idx):
        if self._prepared_tokens is None:
            raise RuntimeError("mark_layer_written requires prepare_append first")
        self.pool._validate_layer(layer_idx)
        if layer_idx in self._layers_written:
            raise RuntimeError(f"layer {layer_idx} was already marked written")
        for handle in self.handles:
            handle.mark_layer_written(layer_idx)
        self._layers_written.add(layer_idx)

    def get_layer_cache(self, layer_idx):
        """Return physical blocks without claiming that a kernel has written."""
        self.pool._validate_layer(layer_idx)
        return self.pool.physical_blocks(layer_idx)

    def get_page_table(self, layer_idx):
        # Page ids are aligned across layers in KVPagePool, but retain the layer
        # argument so hybrid cache adapters can expose the same protocol.
        self.pool._validate_layer(layer_idx)
        return self.page_table

    def advance(self, num_tokens):
        """Commit a prepared append after all layer kernels have completed."""
        if self._prepared_tokens is None:
            raise RuntimeError("advance requires prepare_append first")
        supplied_lengths = self._normalise_query_lengths(num_tokens)
        if isinstance(num_tokens, int):
            matches = num_tokens == self._prepared_tokens
        else:
            matches = supplied_lengths == self.query_lengths
        if not matches:
            raise ValueError(
                f"advance({num_tokens}) does not match prepared query lengths {self.query_lengths} "
                f"(padded width {self._prepared_tokens})"
            )
        missing = set(range(self.pool.num_layers)) - self._layers_written
        if missing:
            raise RuntimeError(f"cannot advance; layers not written: {sorted(missing)}")

        # Two-phase publish: validate every handle and allocate the next device
        # metadata while all reservations are still abortable. The page table
        # was already built after prepare_append() and page ownership does not
        # change at commit, so only sequence lengths need replacing here.
        next_lengths = [handle._validate_commit_append() for handle in self.handles]
        int32_max = torch.iinfo(torch.int32).max
        if any(length > int32_max for length in next_lengths):
            raise OverflowError("KV cache sequence length exceeds int32 metadata capacity")
        next_seqlens_index, next_cache_seqlens = self._stage_cache_seqlens(next_lengths)

        # From here onward, only Python/tensor reference assignments remain;
        # there is no allocation or device kernel that can strand a partial
        # commit after one handle has advanced.
        indices = range(len(self.handles))
        for index in indices:
            self.handles[index]._commit_append_prevalidated(next_lengths[index])
        self._cache_seqlens_buffer_index = next_seqlens_index
        self.cache_seqlens = next_cache_seqlens
        self._prepared_tokens = None
        self.query_lengths = None
        self.query_lengths_tensor = None
        self._layers_written.clear()

    def abort_append(self):
        for handle in self.handles:
            if handle.pending is not None:
                handle.abort_append()
        self._prepared_tokens = None
        self.query_lengths = None
        self.query_lengths_tensor = None
        self._layers_written.clear()
        # Handle lengths never changed while the append was pending, so abort
        # only needs to republish the restored page ownership.
        self._refresh_page_table()


@dataclass(frozen=True)
class _PrefixEntry:
    cache_namespace: str
    tokens: tuple[int, ...]
    page_ids: tuple[int, ...]
    length: int
    payload: object | None


@dataclass(frozen=True)
class PrefixMatch:
    tokens: tuple[int, ...]
    handle: PagedKVHandle
    payload: object | None = None
    cache_namespace: str = "default:"

    @property
    def matched_length(self):
        return len(self.tokens)


class PrefixKVCache:
    """Exact-token prefix snapshots with LRU eviction.

    ``max_entries`` is the LRU capacity; zero disables cross-request caching.
    Each entry owns one reference to every page in its snapshot. Lookups create
    a request with additional references; appending into a shared partial final
    page triggers request-side COW.
    """

    def __init__(self, pool, *, max_entries):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 0:
            raise ValueError(f"max_entries must be a non-negative integer, got {max_entries!r}")
        self.pool = pool
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple[str, tuple[int, ...]], _PrefixEntry] = OrderedDict()
        self.eviction_count = 0

    def __len__(self):
        return len(self._entries)

    @property
    def keys(self):
        return tuple(entry.tokens for entry in self._entries.values())

    @property
    def namespaced_keys(self):
        return tuple(self._entries.keys())

    def contains_exact(self, tokens, *, cache_namespace=None):
        tokens = _normalise_tokens(tokens)
        namespace = _normalise_cache_namespace(cache_namespace)
        return (namespace, tokens) in self._entries

    def _release_entry(self, entry):
        for page_id in entry.page_ids:
            self.pool.release_page(page_id)

    @staticmethod
    def _clone_payload(payload):
        return payload.clone() if isinstance(payload, torch.Tensor) else payload

    def store(self, tokens, handle, *, payload=None, cache_namespace=None):
        if self.max_entries == 0:
            return
        tokens = _normalise_tokens(tokens)
        namespace = _normalise_cache_namespace(cache_namespace)
        if handle.pool is not self.pool:
            raise ValueError("prefix handle belongs to a different KVPagePool")
        handle._ensure_idle()
        if len(tokens) != handle.length:
            raise ValueError(
                f"prefix has {len(tokens)} tokens but request cache length is {handle.length}"
            )

        cloned_payload = self._clone_payload(payload)
        page_ids = handle.page_ids
        entry = _PrefixEntry(
            cache_namespace=namespace,
            tokens=tokens,
            page_ids=page_ids,
            length=handle.length,
            payload=cloned_payload,
        )

        retained = []
        try:
            for page_id in page_ids:
                self.pool.retain_page(page_id)
                retained.append(page_id)
        except Exception:
            for page_id in reversed(retained):
                self.pool.release_page(page_id)
            raise

        key = (namespace, tokens)
        replacement = self._entries.pop(key, None)
        try:
            self._entries[key] = entry
        except Exception:
            if replacement is not None:
                self._entries[key] = replacement
            for page_id in reversed(retained):
                self.pool.release_page(page_id)
            raise
        if replacement is not None:
            self._release_entry(replacement)

        while len(self._entries) > self.max_entries:
            _, evicted = self._entries.popitem(last=False)
            self._release_entry(evicted)
            self.eviction_count += 1

    def lookup_exact(self, tokens, request_id=None, *, cache_namespace=None):
        result = self.lookup_exact_with_payload(
            tokens, request_id=request_id, cache_namespace=cache_namespace
        )
        return None if result is None else result[0]

    def lookup_exact_with_payload(self, tokens, request_id=None, *, cache_namespace=None):
        tokens = _normalise_tokens(tokens)
        namespace = _normalise_cache_namespace(cache_namespace)
        key = (namespace, tokens)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        handle = self.pool._spawn_request(
            entry.page_ids,
            entry.length,
            request_id=request_id,
        )
        try:
            payload = self._clone_payload(entry.payload)
        except Exception:
            handle.close()
            raise
        return handle, payload

    def match_longest(self, tokens, request_id=None, *, cache_namespace=None):
        """Return the longest cached sequence that exactly prefixes ``tokens``."""
        tokens = _normalise_tokens(tokens)
        namespace = _normalise_cache_namespace(cache_namespace)
        best_key = None
        for key_namespace, key_tokens in self._entries:
            if key_namespace != namespace:
                continue
            if (
                len(key_tokens) <= len(tokens)
                and tokens[: len(key_tokens)] == key_tokens
                and (best_key is None or len(key_tokens) > len(best_key[1]))
            ):
                best_key = (key_namespace, key_tokens)
        if best_key is None:
            return None
        entry = self._entries[best_key]
        self._entries.move_to_end(best_key)
        handle = self.pool._spawn_request(
            entry.page_ids,
            entry.length,
            request_id=request_id,
        )
        try:
            payload = self._clone_payload(entry.payload)
        except Exception:
            handle.close()
            raise
        return PrefixMatch(
            tokens=entry.tokens,
            handle=handle,
            payload=payload,
            cache_namespace=namespace,
        )

    def evict_lru(self, count=1):
        """Evict up to ``count`` least-recently-used entries."""
        _require_positive_int("count", count)
        evicted_keys = []
        for _ in range(min(count, len(self._entries))):
            _key, entry = self._entries.popitem(last=False)
            self._release_entry(entry)
            self.eviction_count += 1
            evicted_keys.append(entry.tokens)
        return tuple(evicted_keys)

    def clear(self):
        while self._entries:
            _, entry = self._entries.popitem(last=False)
            self._release_entry(entry)

    def close(self):
        self.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
