"""Single-worker continuous batching over repo-native paged KV caches.

The public ``generate`` stream emits one request: each yield is
``([token], [mask])``. Pool and prefix-cache
mutations happen only on the background worker thread.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import count
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread, get_ident
from typing import Any, cast

import torch

from chat.engine import sample_next_token
from chat.kv_cache import KVPagePool, PagedKVBatchView, PagePoolExhausted, PrefixKVCache
from chat.windowed_kv_cache import WindowedKVPagePool, WindowedPagedKVBatchView
from nanochat.common import COMPUTE_DTYPE
from nanochat.model.flash_attention import supports_ragged_kv_queries

_DONE = object()


class ContinuousBatchingCapacityError(RuntimeError):
    """Raised when the bounded pending generation queue is full."""


@dataclass(frozen=True)
class _TokenMessage:
    token: int
    mask: int = 1
    emitted_at: float = 0.0


@dataclass(frozen=True)
class _ErrorMessage:
    error: BaseException


@dataclass
class _Request:
    request_id: str
    prompt: tuple[int, ...]
    max_tokens: int | None
    temperature: float
    top_k: int | None
    top_p: float | None
    logits_softcap: float
    repetition_penalty: float
    presence_penalty: float
    frequency_penalty: float
    rng: torch.Generator
    output: Queue = field(default_factory=Queue)
    cancelled: Event = field(default_factory=Event)
    done: Event = field(default_factory=Event)
    kv_handle: object | None = None
    prefill_offset: int = 0
    current_tokens: list[int] = field(default_factory=list)
    decode_token: int | None = None
    stop_token_ids: frozenset[int] = field(default_factory=frozenset)
    generated: int = 0
    phase: str = "pending"
    submitted_at: float | None = None
    admitted_at: float | None = None
    finished_at: float | None = None
    admission_barrier: Event | None = None



class GenerationHandle:
    """Cancelable stream returned by ``ContinuousBatchingEngine.submit``."""

    def __init__(self, request, wake_worker):
        self._request = request
        self._wake_worker = wake_worker
        self._last_emitted_at = None
        self._exhausted = False

    @property
    def request_id(self):
        return self._request.request_id

    @property
    def done(self):
        return self._request.done.is_set()

    @property
    def submitted_at(self):
        return self._request.submitted_at

    @property
    def last_emitted_at(self):
        return self._last_emitted_at

    def cancel(self):
        self._request.cancelled.set()
        self._wake_worker.set()

    def wait(self, timeout=None):
        return self._request.done.wait(timeout)

    def __iter__(self):
        return self

    def __next__(self):
        if self._exhausted:
            raise StopIteration
        message = self._request.output.get()
        self._wake_worker.set()
        if message is _DONE:
            self._exhausted = True
            raise StopIteration
        if isinstance(message, _ErrorMessage):
            self._exhausted = True
            raise message.error
        self._last_emitted_at = message.emitted_at
        return [message.token], [message.mask]


class ContinuousBatchingEngine:
    """Continuously admit requests and batch one-token decode steps."""

    def __init__(
        self,
        model,
        tokenizer,
        max_batch_size=8,
        page_size=256,
        num_pages=64,
        prefill_chunk_size=256,
        prefix_cache_entries=64,
        kv_cache_dtype="compute",
        record_decode_events=False,
        max_pending_requests=256,
        prefix_cache_namespace=None,
        batch_token_budget=None,
        hybrid_batching=False,
        local_kv_pages=None,
        record_kv_usage=False,
    ):
        for name, value in (
            ("max_batch_size", max_batch_size),
            ("page_size", page_size),
            ("num_pages", num_pages),
            ("prefill_chunk_size", prefill_chunk_size),
            ("max_pending_requests", max_pending_requests),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if batch_token_budget is None:
            batch_token_budget = prefill_chunk_size + max_batch_size
        if type(batch_token_budget) is not int or batch_token_budget < max_batch_size:
            raise ValueError("batch_token_budget must be an integer >= max_batch_size")
        if (
            isinstance(prefix_cache_entries, bool)
            or not isinstance(prefix_cache_entries, int)
            or prefix_cache_entries < 0
        ):
            raise ValueError("prefix_cache_entries must be a non-negative integer")
        if kv_cache_dtype != "compute":
            raise ValueError("kv_cache_dtype must be 'compute'")
        if not isinstance(hybrid_batching, bool):
            raise TypeError("hybrid_batching must be a boolean")
        if not isinstance(record_decode_events, bool):
            raise TypeError("record_decode_events must be a boolean")
        if not isinstance(record_kv_usage, bool):
            raise TypeError("record_kv_usage must be a boolean")

        self.model = model
        self.tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.prefill_chunk_size = prefill_chunk_size
        self.batch_token_budget = batch_token_budget
        self.hybrid_batching = hybrid_batching
        self.kv_cache_dtype = kv_cache_dtype
        self.record_decode_events = record_decode_events
        self.record_kv_usage = record_kv_usage
        self.batched_greedy = os.environ.get("NANOCHAT_ENABLE_BATCHED_GREEDY") == "1"
        self.prefix_cache_namespace = prefix_cache_namespace
        self.device = torch.device(model.get_device())
        self.compute_dtype = getattr(model, "compute_dtype", COMPUTE_DTYPE)
        if (
            not isinstance(self.compute_dtype, torch.dtype)
            or not self.compute_dtype.is_floating_point
        ):
            raise TypeError("model.compute_dtype must be a floating-point torch.dtype")
        config = model.config
        if local_kv_pages is None:
            self.pool = KVPagePool(
                num_layers=config.n_layer,
                num_pages=num_pages,
                page_size=page_size,
                num_kv_heads=config.n_kv_head,
                head_dim=config.n_embd // config.n_head,
                device=self.device,
                dtype=self.compute_dtype,
            )
        else:
            self.pool = WindowedKVPagePool(
                model, num_pages=num_pages, local_num_pages=local_kv_pages,
                page_size=page_size, device=self.device, dtype=self.compute_dtype,
            )
        self.prefix_cache = PrefixKVCache(self.pool, max_entries=prefix_cache_entries)
        self._pending = Queue(maxsize=max_pending_requests)
        self._stop = Event()
        self._wake_worker = Event()
        # Linearizes request admission against shutdown. Without this lock a
        # submitter can observe ``_closed == False``, lose the race to close(),
        # and enqueue behind the stop sentinel after the worker's final drain.
        self._lifecycle_lock = Lock()
        self._closed = False
        self._request_ids = count()
        self._prefill_cursor = 0
        self._active = {}
        self._active_lock = Lock()
        self._stats_lock = Lock()
        self._stats = {
            "submitted": 0,
            "rejected": 0,
            "completed": 0,
            "cancelled": 0,
            "failed": 0,
            "prefix_exact_hits": 0,
            "prefix_longest_hits": 0,
            "mixed_calls": 0,
            "mixed_page_fallbacks": 0,
            "mixed_input_tokens": 0,
            "mixed_padded_tokens": 0,
            "prefill_calls": 0,
            "prefill_tokens": 0,
            "decode_calls": 0,
            "decode_rows": 0,
            "decode_wall_time_sec": 0.0,
            "decode_only_wall_time_sec": 0.0,
            # Preserve useful recent health history without the previous
            # unbounded service-memory growth. Benchmarks opt into exact trace.
            "decode_batch_sizes": [] if record_decode_events else deque(maxlen=256),
            "decode_events": [],
            "worker_thread_id": None,
        }
        if self.record_kv_usage:
            self._stats.update(kv_peak_allocated_pages=0, kv_peak_active_fragmentation_tokens=0)
        self._terminal_tokens, self._penalty_exempt_tokens = self._token_sets()
        self._worker = Thread(
            target=self._worker_main, name="nanochat-continuous-batcher", daemon=True
        )
        self._worker.start()

    def _token_sets(self):
        terminals = set(cast(Iterable[int], self.tokenizer.get_stop_token_ids()))
        get_control_token_ids = getattr(self.tokenizer, "get_control_token_ids", None)
        exempt = (
            set(cast(Iterable[int], get_control_token_ids()))
            if callable(get_control_token_ids)
            else set(terminals)
        )
        return terminals, exempt

    def _normalize_stop_token_ids(self, stop_token_ids):
        terminal_tokens = set(self.tokenizer.get_stop_token_ids())
        if stop_token_ids is None:
            return frozenset(terminal_tokens)

        if isinstance(stop_token_ids, bool):
            raise TypeError("stop_token_ids must be an integer, a sequence of integers, or None")
        if isinstance(stop_token_ids, int):
            stop_iter = (int(stop_token_ids),)
        elif isinstance(stop_token_ids, (list, tuple, set, frozenset)):
            stop_iter = stop_token_ids
        else:
            raise TypeError("stop_token_ids must be an integer, a sequence of integers, or None")

        vocab_size = getattr(self.model.config, "vocab_size", None)
        for token_id in stop_iter:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("every stop token id must be an integer")
            if token_id < 0 or (isinstance(vocab_size, int) and token_id >= vocab_size):
                raise ValueError("stop token id is outside vocabulary")
            terminal_tokens.add(token_id)
        return frozenset(terminal_tokens)

    def _bump(self, name, value: Any = 1):
        with self._stats_lock:
            if name == "decode_batch_sizes":
                self._stats[name].append(value)
            elif name == "decode_events":
                if self.record_decode_events:
                    self._stats[name].append(value)
            else:
                self._stats[name] += value

    def stats(self):
        with self._stats_lock:
            result = dict(self._stats)
            result["decode_batch_sizes"] = tuple(result["decode_batch_sizes"])
            result["decode_events"] = tuple(dict(event) for event in result["decode_events"])
        with self._active_lock:
            result["active_requests"] = len(self._active)
        result["hybrid_batching"] = self.hybrid_batching
        result["batch_token_budget"] = self.batch_token_budget
        result["pending_requests"] = self._pending.qsize()
        result["pool_allocated_pages"] = self.pool.allocated_pages
        if isinstance(self.pool, WindowedKVPagePool):
            result["local_kv_allocated_pages"] = self.pool.local_pool.allocated_pages
            result["local_kv_capacity_pages"] = self.pool.local_pool.num_pages
        result["kv_cache_dtype"] = self.kv_cache_dtype
        result["kv_cache_storage_bytes"] = self.pool.storage_nbytes
        result["kv_cache_scale_bytes"] = self.pool.scale_nbytes
        result["kv_cache_backend"] = "native"
        result["kv_cache_fused_kernel"] = None
        result["prefix_entries"] = len(self.prefix_cache)
        result["record_decode_events"] = self.record_decode_events
        result["decode_batch_history_limit"] = None if self.record_decode_events else 256
        return result

    def clear_prefix_cache(self):
        """Clear cached prefixes before any registered or queued work uses them."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("ContinuousBatchingEngine is closed")
            if self._active_snapshot() or not self._pending.empty():
                raise RuntimeError("prefix cache can only be cleared while the engine is idle")
            self.prefix_cache.clear()

    def submit(
        self,
        tokens,
        max_tokens=None,
        temperature=1.0,
        top_k=None,
        top_p=1.0,
        logits_softcap=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=42,
        stop_token_ids=None,
        _admission_barrier=None,
    ):
        # This early check is only a fast path. The authoritative check and
        # enqueue are performed atomically below.
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("ContinuousBatchingEngine is closed")
        if (
            not isinstance(tokens, list)
            or not tokens
            or any(isinstance(t, bool) or not isinstance(t, int) for t in tokens)
        ):
            raise ValueError("tokens must be a non-empty list of integers")
        vocab_size = getattr(self.model.config, "vocab_size", None)
        if any(
            token < 0 or (isinstance(vocab_size, int) and token >= vocab_size) for token in tokens
        ):
            raise ValueError("tokens must be valid non-negative model vocabulary ids")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0
        ):
            raise ValueError("max_tokens must be None or a non-negative integer")
        context_limit = getattr(self.model.config, "sequence_len", None)
        if isinstance(context_limit, int) and context_limit > 0:
            if len(tokens) > context_limit:
                raise ValueError(
                    f"prompt has {len(tokens)} tokens but model context is {context_limit}"
                )
            # The first sampled token comes from the final prompt logits and
            # therefore needs no additional KV position. Every later token
            # consumes one position in a decode forward.
            available_tokens = context_limit - len(tokens) + 1
            if max_tokens is None:
                max_tokens = available_tokens
            elif max_tokens > available_tokens:
                raise ValueError(
                    f"prompt plus max_tokens exceeds model context: "
                    f"{len(tokens)} + {max_tokens} - 1 > {context_limit}"
                )

        def finite_number(name, value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite number")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            return value

        temperature = finite_number("temperature", temperature)
        logits_softcap = finite_number("logits_softcap", logits_softcap)
        repetition_penalty = finite_number("repetition_penalty", repetition_penalty)
        presence_penalty = finite_number("presence_penalty", presence_penalty)
        frequency_penalty = finite_number("frequency_penalty", frequency_penalty)
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0.0 <= logits_softcap <= 1000.0:
            raise ValueError("logits_softcap must be in [0, 1000]")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0
        ):
            raise ValueError("top_k must be None or a non-negative integer")
        if top_p is not None:
            top_p = finite_number("top_p", top_p)
            if not 0 < top_p <= 1:
                raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        request_id = f"continuous-{next(self._request_ids)}"
        rng = torch.Generator(device=self.device)
        rng.manual_seed(seed)
        request = _Request(
            request_id=request_id,
            prompt=tuple(tokens),
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            logits_softcap=logits_softcap,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            rng=rng,
            # Sampling penalties apply only to generated output, never to the
            # request prompt or its ChatML protocol controls.
            current_tokens=[],
            stop_token_ids=self._normalize_stop_token_ids(stop_token_ids),
            admission_barrier=_admission_barrier,
        )
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("ContinuousBatchingEngine is closed")
            request.submitted_at = time.perf_counter()
            try:
                self._pending.put_nowait(request)
            except Full as exc:
                self._bump("rejected")
                raise ContinuousBatchingCapacityError(
                    "continuous batching pending queue is full"
                ) from exc
            self._bump("submitted")
            self._wake_worker.set()
        return GenerationHandle(request, self._wake_worker)

    def submit_batch(self, token_rows, *, seed=42, defer_release=False, **kwargs):
        """Admit independently seeded requests behind one release barrier.

        Every row is validated before the barrier opens, so the worker cannot
        prefill an early row while the caller is still submitting later rows.
        """
        if not isinstance(token_rows, (list, tuple)) or not token_rows:
            raise ValueError("token_rows must be a non-empty sequence")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        if not isinstance(defer_release, bool):
            raise TypeError("defer_release must be a boolean")
        barrier = Event()
        handles = []
        batch_started = time.perf_counter()
        try:
            for row_index, tokens in enumerate(token_rows):
                handles.append(
                    self.submit(
                        list(tokens),
                        seed=seed + row_index * 1_000_003,
                        _admission_barrier=barrier,
                        **kwargs,
                    )
                )
        except BaseException:
            for handle in handles:
                handle.cancel()
            barrier.set()
            raise
        for handle in handles:
            handle._request.submitted_at = batch_started
        if not defer_release:
            barrier.set()
            self._wake_worker.set()
        return handles

    @staticmethod
    def release_batch(handles):
        """Open the shared admission barrier for a deferred request batch.

        Deferred time is controlled by the caller rather than spent waiting in
        the scheduler, so latency starts when the batch is actually released.
        """
        if not handles:
            raise ValueError("handles must be non-empty")
        barriers = {handle._request.admission_barrier for handle in handles}
        if len(barriers) != 1 or None in barriers:
            raise ValueError("handles do not belong to one deferred request batch")
        barrier = barriers.pop()
        released_at = time.perf_counter()
        for handle in handles:
            handle._request.submitted_at = released_at
        barrier.set()
        handles[0]._wake_worker.set()
        return released_at

    def generate(self, tokens, num_samples=1, **kwargs):
        if type(num_samples) is not int or num_samples != 1:
            raise ValueError("continuous streaming requires num_samples=1; use generate_batch for multiple samples")
        handle = self.submit(tokens, **kwargs)
        try:
            yield from handle
        finally:
            if not handle.done:
                handle.cancel()

    def generate_batch(self, tokens, num_samples=1, **kwargs):
        """Generate independent samples from a shared prompt."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        return self.generate_batch_rows([list(tokens)] * num_samples, **kwargs)

    def generate_batch_rows(
        self,
        token_rows,
        *,
        include_terminal_tokens=False,
        stop_token_ids=None,
        on_stream_event=None,
        on_queue_time=None,
        request_interval_sec=0.0,
        **kwargs,
    ):
        """Generate independently seeded streams, including for different prompt lengths.

        The optional observer receives (row, submitted_at, event_at, finished)
        for worker emissions of returned tokens and request completion.
        ``on_queue_time`` receives (row, seconds) at request completion.
        A positive interval submits independent rows against a monotonic clock.
        """
        if on_stream_event is not None and not callable(on_stream_event):
            raise TypeError("on_stream_event must be callable")
        if on_queue_time is not None and not callable(on_queue_time):
            raise TypeError("on_queue_time must be callable")
        if not math.isfinite(request_interval_sec) or request_interval_sec < 0:
            raise ValueError("request_interval_sec must be finite and non-negative")
        if not isinstance(token_rows, (list, tuple)) or not token_rows:
            raise ValueError("token_rows must be a non-empty sequence")
        if not isinstance(include_terminal_tokens, bool):
            raise TypeError("include_terminal_tokens must be bool")
        call_kwargs = dict(kwargs)
        base_seed = call_kwargs.pop("seed", 42)
        if isinstance(base_seed, bool) or not isinstance(base_seed, int):
            raise TypeError("seed must be an integer")
        handles = [] if request_interval_sec else self.submit_batch(
            token_rows,
            seed=base_seed,
            stop_token_ids=stop_token_ids,
            **call_kwargs,
        )
        results = [list(tokens) for tokens in token_rows]
        masks = [[0] * len(tokens) for tokens in token_rows]
        pending = set(range(len(handles)))
        terminal_seen = set()
        arrival_started = time.perf_counter()

        def consume(index, message):
            self._wake_worker.set()
            handle = handles[index]
            if message is _DONE:
                pending.discard(index)
                if on_stream_event is not None:
                    on_stream_event(index, handle.submitted_at, handle._request.finished_at, True)
                if on_queue_time is not None and handle._request.admitted_at is not None:
                    on_queue_time(index, handle._request.admitted_at - handle.submitted_at)
                return
            if isinstance(message, _ErrorMessage):
                raise message.error
            handle._last_emitted_at = message.emitted_at
            token = message.token
            if index in terminal_seen:
                raise RuntimeError("continuous request emitted data after a terminal token")
            if token in handle._request.stop_token_ids:
                terminal_seen.add(index)
                if not include_terminal_tokens:
                    return
            results[index].append(token)
            masks[index].append(message.mask)
            if on_stream_event is not None:
                on_stream_event(index, handle.submitted_at, message.emitted_at, False)

        try:
            # Drain every row together. Sequentially exhausting one handle
            # lets all other rows accumulate output and makes a nominally
            # batched request look serial to the caller.
            while pending or len(handles) < len(token_rows):
                if len(handles) < len(token_rows):
                    index = len(handles)
                    next_arrival = arrival_started + index * request_interval_sec
                    if next_arrival <= time.perf_counter():
                        handles.append(self.submit(
                            list(token_rows[index]), seed=base_seed + index * 1_000_003,
                            stop_token_ids=stop_token_ids, **call_kwargs,
                        ))
                        pending.add(index)
                    elif not pending:
                        time.sleep(max(0.0, next_arrival - time.perf_counter()))
                        continue
                made_progress = False
                for index in tuple(pending):
                    try:
                        message = handles[index]._request.output.get_nowait()
                    except Empty:
                        continue
                    consume(index, message)
                    made_progress = True
                if not made_progress:
                    index = next(iter(pending))
                    timeout = 0.01
                    if len(handles) < len(token_rows):
                        next_arrival = arrival_started + len(handles) * request_interval_sec
                        timeout = min(timeout, max(0.0, next_arrival - time.perf_counter()))
                    try:
                        message = handles[index]._request.output.get(timeout=timeout)
                    except Empty:
                        continue
                    consume(index, message)
        finally:
            for handle in handles:
                if not handle.done:
                    handle.cancel()
        return results, masks

    def _register(self, request):
        with self._active_lock:
            if len(self._active) >= self.max_batch_size:
                return False
            self._active[request.request_id] = request
            return True

    def _remove(self, request):
        with self._active_lock:
            self._active.pop(request.request_id, None)

    def _drain_pending(self, first=None):
        # Linearize dequeue/registration with submit, close and idle-only
        # prefix-cache maintenance. A worker that already dequeued ``first``
        # has not touched scheduler or cache state until this lock is acquired.
        with self._lifecycle_lock:
            # ``first`` is only supplied after observing an empty active set,
            # so failure is an internal invariant violation.
            if first is not None and not self._register(first):
                raise RuntimeError("continuous batching admission invariant violated")
            while len(self._active_snapshot()) < self.max_batch_size:
                try:
                    item = self._pending.get_nowait()
                except Empty:
                    break
                if not self._register(item):
                    raise RuntimeError("continuous batching admission invariant violated")

    def _finish(self, request, *, error=None, cancelled=False):
        if request.phase == "done":
            return
        request.phase = "done"
        if request.kv_handle is not None:
            request.kv_handle.close()
            request.kv_handle = None
        self._remove(request)
        if error is not None:
            self._bump("failed")
            request.output.put(_ErrorMessage(error))
        elif cancelled:
            self._bump("cancelled")
        else:
            self._bump("completed")
        request.finished_at = time.perf_counter()
        request.output.put(_DONE)
        request.done.set()

    def _admit(self, request):
        if request.admission_barrier is not None and not request.admission_barrier.is_set():
            return
        if request.cancelled.is_set():
            self._finish(request, cancelled=True)
            return
        request.admitted_at = time.perf_counter()
        if request.max_tokens == 0:
            self._finish(request)
            return
        match = self.prefix_cache.match_longest(
            request.prompt,
            request_id=request.request_id,
            cache_namespace=self.prefix_cache_namespace,
        )
        if match is None:
            request.kv_handle = self.pool.new_request(request.request_id)
            request.prefill_offset = 0
        else:
            # An exact hit needs the cached next-token logits. If an external
            # snapshot has no payload, fall back to a strict shorter prefix.
            if match.matched_length == len(request.prompt) and match.payload is None:
                match.handle.close()
                match = self.prefix_cache.match_longest(
                    request.prompt[:-1],
                    request_id=request.request_id,
                    cache_namespace=self.prefix_cache_namespace,
                )
            if match is None:
                request.kv_handle = self.pool.new_request(request.request_id)
                request.prefill_offset = 0
            else:
                request.kv_handle = match.handle
                request.prefill_offset = match.matched_length
                if match.matched_length == len(request.prompt):
                    self._bump("prefix_exact_hits")
                else:
                    self._bump("prefix_longest_hits")
                if match.matched_length == len(request.prompt) and match.payload is not None:
                    request.phase = "decode"
                    self._sample_and_emit(request, match.payload)
                    return
        request.phase = "prefill"

    @staticmethod
    def _last_logits(logits):
        if logits.ndim == 3:
            if logits.size(1) == 0:
                raise ValueError("model returned no logits for a final/decode call")
            return logits[:, -1, :]
        if logits.ndim == 2:
            return logits
        raise ValueError(f"expected logits with 2 or 3 dimensions, got {tuple(logits.shape)}")

    def _run_model(
        self,
        ids,
        requests,
        *,
        logits_to_keep,
        skip_logits=False,
        append_lengths=None,
        logits_row_indices=None,
    ):
        batch_view = (
            WindowedPagedKVBatchView if isinstance(self.pool, WindowedKVPagePool) else PagedKVBatchView
        )
        batch = batch_view([request.kv_handle for request in requests])
        append_lengths = ids.size(1) if append_lengths is None else append_lengths
        batch.prepare_append(append_lengths)
        try:
            if self.record_kv_usage:
                self._measure_kv_usage()
            prepare_context = getattr(self.model, "prepare_context", None)
            if callable(prepare_context):
                prepare_context(batch.get_required_position(ids.size(1)))
            with torch.inference_mode():
                kwargs = {
                    "kv_cache": batch,
                    "logits_to_keep": logits_to_keep,
                    "skip_logits": skip_logits,
                }
                if logits_row_indices is not None:
                    kwargs["logits_row_indices"] = logits_row_indices
                logits = self.model.forward(ids, **kwargs)
            if any(request.kv_handle.pending is not None for request in requests):
                batch.abort_append()
                raise RuntimeError("paged model returned without advancing its KV batch")
            return logits
        except Exception:
            if any(request.kv_handle.pending is not None for request in requests):
                batch.abort_append()
            raise

    def _measure_kv_usage(self):
        # Count shared physical pages once. Retained prefix-only pages are in
        # total occupancy; fragmentation describes active reservations.
        windowed = isinstance(self.pool, WindowedKVPagePool)
        page_size = self.pool.full_pool.page_size if windowed else self.pool.page_size
        active_pages = {}
        for request in self._active_snapshot():
            handle = request.kv_handle
            if handle is None:
                continue
            handles = (handle.full, handle.local) if windowed else (handle,)
            for cache in handles:
                length = cache.length + (cache.pending.num_tokens if cache.pending is not None else 0)
                for index, page_id in enumerate(cache.page_ids):
                    key = (id(cache.pool), page_id)
                    filled = min(page_size, length - index * page_size)
                    active_pages[key] = max(active_pages.get(key, 0), filled)
        fragmentation = len(active_pages) * page_size - sum(active_pages.values())
        with self._stats_lock:
            self._stats["kv_peak_allocated_pages"] = max(
                self._stats["kv_peak_allocated_pages"], self.pool.allocated_pages
            )
            self._stats["kv_peak_active_fragmentation_tokens"] = max(
                self._stats["kv_peak_active_fragmentation_tokens"], fragmentation
            )

    def _evict_and_retry(self, callback):
        while True:
            try:
                return callback()
            except PagePoolExhausted:
                if not self.prefix_cache.evict_lru(1):
                    raise

    def _prefill_chunk(self, request, token_budget):
        start = request.prefill_offset
        remaining = len(request.prompt) - start
        if remaining <= 0:
            raise RuntimeError("prefill request has no remaining tokens")
        chunk_len = min(self.prefill_chunk_size, remaining, token_budget)
        return request.prompt[start : start + chunk_len], chunk_len == remaining

    def _commit_prefill_chunk(self, request, chunk_len, next_logits=None):
        self._bump("prefill_calls")
        self._bump("prefill_tokens", chunk_len)
        request.prefill_offset += chunk_len
        if next_logits is not None and not request.cancelled.is_set():
            self.prefix_cache.store(
                request.prompt,
                request.kv_handle,
                payload=next_logits,
                cache_namespace=self.prefix_cache_namespace,
            )
            request.phase = "decode"

    def _prefill_one_chunk(self, request, token_budget):
        chunk, is_last = self._prefill_chunk(request, token_budget)
        ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
        logits = self._evict_and_retry(
            lambda: self._run_model(ids, [request], logits_to_keep=1, skip_logits=not is_last)
        )
        next_logits = self._last_logits(logits)[0] if is_last else None
        self._commit_prefill_chunk(request, len(chunk), next_logits)
        if next_logits is not None:
            self._sample_and_emit(request, next_logits)

    def _sample_tensor(self, request, logits):
        if request.phase == "done" or request.cancelled.is_set():
            return None
        row_logits = logits.reshape(1, -1)
        return sample_next_token(
            row_logits,
            request.rng,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            logits_softcap=request.logits_softcap,
            token_histories=[request.current_tokens],
            repetition_penalty=request.repetition_penalty,
            presence_penalty=request.presence_penalty,
            frequency_penalty=request.frequency_penalty,
            exempt_token_ids=self._penalty_exempt_tokens,
        )

    def _emit_sampled_token(self, request, token):
        if request.phase == "done" or request.cancelled.is_set():
            return
        token = int(token)
        request.current_tokens.append(token)
        request.generated += 1
        request.output.put(_TokenMessage(token, emitted_at=time.perf_counter()))
        time.sleep(0)  # yield to stream consumers and cancellation callers

        terminal = token in request.stop_token_ids
        at_limit = request.max_tokens is not None and request.generated >= request.max_tokens
        if terminal or at_limit:
            self._finish(request)
        else:
            request.decode_token = token

    def _sample_and_emit(self, request, logits):
        next_id = self._sample_tensor(request, logits)
        if next_id is not None:
            # One host transfer is required to stream the sampled token. Decode
            # batches combine this transfer across all rows below.
            self._emit_sampled_token(request, next_id.reshape(-1).tolist()[0])

    def _decode_batch(self, requests):
        requests = [
            request
            for request in requests
            if request.phase == "decode" and not request.cancelled.is_set()
        ]
        if not requests:
            return
        decode_started = time.perf_counter()
        ids = torch.tensor(
            [[request.decode_token] for request in requests], dtype=torch.long, device=self.device
        )
        logits = self._evict_and_retry(lambda: self._run_model(ids, requests, logits_to_keep=1))
        self._emit_batch_tokens(
            requests, self._last_logits(logits), decode_count=len(requests), started=decode_started
        )

    def _sample_decode_rows(self, requests, logits):
        if self.batched_greedy and len(requests) > 1 and all(
            request.phase != "done" and not request.cancelled.is_set()
            and request.temperature == 0.0 and request.logits_softcap == 0.0
            and request.repetition_penalty == 1.0 and request.presence_penalty == 0.0
            and request.frequency_penalty == 0.0
            for request in requests
        ):
            # The plain greedy path consumes no RNG and already ignores top-k/p.
            return logits.argmax(dim=-1).tolist()
        sampled = [
            self._sample_tensor(request, logits[row]) for row, request in enumerate(requests)
        ]
        sampled_tensors = [token for token in sampled if token is not None]
        if not sampled_tensors and self.device.type == "cuda":
            # A fully cancelled batch has no .tolist() synchronization below.
            torch.cuda.synchronize(self.device)
        sampled_tokens = iter(
            torch.cat(sampled_tensors, dim=0).reshape(-1).tolist() if sampled_tensors else []
        )
        return [None if tensor is None else next(sampled_tokens) for tensor in sampled]

    def _emit_batch_tokens(self, requests, logits, *, decode_count, started, mixed=False):
        self._bump("decode_calls")
        sampled_tokens = self._sample_decode_rows(requests, logits)
        decode_finished = time.perf_counter()
        duration = decode_finished - started
        self._bump("decode_rows", decode_count)
        self._bump("decode_wall_time_sec", duration)
        if not mixed:
            self._bump("decode_only_wall_time_sec", duration)
        self._bump("decode_batch_sizes", decode_count)
        self._bump(
            "decode_events",
            {
                "batch_size": decode_count,
                "duration_sec": duration,
                "mixed": mixed,
            },
        )
        if all(token is None for token in sampled_tokens):
            # All rows may have been cancelled while the batched model call was
            # in flight. The next scheduler pass finalizes them as cancelled.
            return
        for request, token in zip(requests, sampled_tokens, strict=True):
            request.decode_token = None
            if token is not None:
                self._emit_sampled_token(request, token)

    def _try_hybrid_batch(self, decode, prefill):
        decode_count = len(decode)
        # The current model consumes a rectangular tensor even for ragged KV.
        # Bound its actual width as well as the number of valid input tokens.
        prefill_budget = self.batch_token_budget // (decode_count + 1)
        chunk, is_last = self._prefill_chunk(prefill, prefill_budget)
        width = len(chunk)
        rows = [[request.decode_token] + [0] * (width - 1) for request in decode]
        ids = torch.tensor([*rows, chunk], dtype=torch.long, device=self.device)
        requests = [*decode, prefill]
        lengths = (*([1] * decode_count), width)
        started = time.perf_counter()
        try:
            logits = self._evict_and_retry(
                lambda: self._run_model(
                    ids,
                    requests,
                    logits_to_keep=1,
                    append_lengths=lengths,
                    logits_row_indices=None if is_last else tuple(range(decode_count)),
                )
            )
        except PagePoolExhausted:
            # Reservations are rolled back by the paged batch before retrying.
            self._bump("mixed_page_fallbacks")
            return False

        self._bump("mixed_calls")
        self._bump("mixed_input_tokens", sum(lengths))
        self._bump("mixed_padded_tokens", ids.numel() - sum(lengths))
        logits = self._last_logits(logits)
        self._commit_prefill_chunk(prefill, width, logits[-1] if is_last else None)
        self._emit_batch_tokens(
            requests if is_last else decode,
            logits,
            decode_count=decode_count,
            started=started,
            mixed=True,
        )
        return True

    def _decode_with_page_backpressure(self, requests):
        """Decode a ready batch without letting one page miss kill healthy rows.

        A paged append is transactional, so after a batch-level allocation
        failure it is safe to retry rows individually. Rows that still cannot
        obtain a page remain active while another row makes progress and may
        release capacity. If *no* row can progress, fail only the newest
        blocked request; otherwise the scheduler would spin forever with a
        physically undersized page pool.
        """
        if not requests:
            return
        try:
            self._decode_batch(requests)
            return
        except PagePoolExhausted:
            if len(requests) == 1:
                raise

        progressed = 0
        blocked = []
        for request in requests:
            if request.phase != "decode" or request.cancelled.is_set():
                continue
            try:
                self._decode_batch([request])
                progressed += 1
            except PagePoolExhausted as exc:
                blocked.append((request, exc))
            except Exception as exc:
                self._finish(request, error=exc)

        if blocked and progressed == 0:
            request, exc = blocked[-1]
            self._finish(request, error=exc)

    def _active_snapshot(self):
        with self._active_lock:
            return list(self._active.values())

    def _run_scheduled_batches(self, snapshot):
        # Each ready decode reserves one input token. The output queue bound
        # keeps a slow stream consumer from running ahead of its reader.
        decode_ready = [
            request
            for request in snapshot
            if request.phase == "decode"
            and request.decode_token is not None
            and not request.cancelled.is_set()
            and request.output.qsize() < 2
        ]
        prefill_ready = [
            request
            for request in snapshot
            if request.phase == "prefill" and not request.cancelled.is_set()
        ]
        if not decode_ready and not prefill_ready:
            return False
        prefill = None
        if prefill_ready:
            index = self._prefill_cursor % len(prefill_ready)
            self._prefill_cursor = (index + 1) % len(prefill_ready)
            prefill = prefill_ready[index]

        if (
            self.hybrid_batching
            and decode_ready
            and prefill is not None
            and supports_ragged_kv_queries()
            and not self._stop.is_set()
        ):
            try:
                if self._try_hybrid_batch(decode_ready, prefill):
                    return True
            except Exception as exc:
                # Once the mixed forward commits, replaying would append KV twice.
                for request in [*decode_ready, prefill]:
                    self._finish(request, error=exc)
                return True

        try:
            self._decode_with_page_backpressure(decode_ready)
        except Exception as exc:
            for request in decode_ready:
                self._finish(request, error=exc)

        if prefill is not None and not prefill.cancelled.is_set() and not self._stop.is_set():
            try:
                self._prefill_one_chunk(prefill, self.batch_token_budget - len(decode_ready))
            except Exception as exc:
                self._finish(prefill, error=exc)
        return True

    def _worker_main(self):
        with self._stats_lock:
            self._stats["worker_thread_id"] = get_ident()
        try:
            while not self._stop.is_set():
                # Clear before testing readiness so concurrent notifications
                # remain visible when the worker decides it needs to wait.
                self._wake_worker.clear()
                if not self._active_snapshot():
                    try:
                        first = self._pending.get(timeout=0.05)
                    except Empty:
                        continue
                    # Coalesce requests that arrive together before the first
                    # prefill. Active decode ticks do not pay this delay.
                    time.sleep(0.001)
                    self._drain_pending(first)
                else:
                    self._drain_pending()
                if self._stop.is_set():
                    break

                snapshot = self._active_snapshot()
                for request in snapshot:
                    if request.phase == "pending":
                        try:
                            self._admit(request)
                        except Exception as exc:
                            self._finish(request, error=exc)
                snapshot = self._active_snapshot()
                for request in snapshot:
                    if request.cancelled.is_set():
                        self._finish(request, cancelled=True)

                snapshot = self._active_snapshot()
                if snapshot and not self._run_scheduled_batches(snapshot):
                    self._wake_worker.wait()
        finally:
            for request in self._active_snapshot():
                self._finish(request, cancelled=True)
            while True:
                try:
                    request = self._pending.get_nowait()
                except Empty:
                    break
                self._finish(request, cancelled=True)
            self.prefix_cache.close()

    def close(self):
        with self._lifecycle_lock:
            if not self._closed:
                self._closed = True
                self._stop.set()
                self._wake_worker.set()
                # The worker's bounded queue read wakes every 50ms. The stop
                # event is sufficient, and unlike a sentinel it cannot block
                # shutdown while this lifecycle lock is held and the queue is
                # full.
        # Concurrent close callers also wait for termination instead of
        # returning while the first caller is still joining the worker.
        self._worker.join(timeout=10)
        if self._worker.is_alive():
            raise RuntimeError("continuous batching worker did not stop")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
