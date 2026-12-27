"""Continuous decoding for independent native requests at shared cache positions."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import count
import time

import torch

from nanochat.engine import KVCache, _sample_next_token
from nanochat.request_sampling import Sampling


@dataclass(frozen=True)
class TokenEvent:
    request_id: int
    token_id: int
    finish_reason: str | None
    time_to_first_token: float
    elapsed_seconds: float
    logprob: float | None = None
    top_logprobs: dict = field(default_factory=dict)
    queue_seconds: float = 0.0


@dataclass
class _Request:
    tokens: tuple[int, ...]
    limit: int
    submitted: float
    sampling: Sampling
    deadline: float | None
    wait: float = 0.0
    cache: KVCache | None = None
    prefilled: int = 0
    generated: int = 0
    last_token: int | None = None
    time_to_first_token: float = field(default=0.0, init=False)


class ContinuousBatch:
    """Single-owner scheduler. Admit or cancel requests between GPU batches."""

    def __init__(
        self,
        engine,
        batch_size,
        *,
        max_pending=None,
        prefill_chunk_size=None,
        pool_bytes=0,
        cache_budget=None,
        total_cache_budget=None,
        kv_dtype="none",
        token_budget=None,
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if prefill_chunk_size is not None and (
            type(prefill_chunk_size) is not int or prefill_chunk_size < 1
        ):
            raise ValueError("prefill_chunk_size must be a positive integer or None")
        self.prefill_chunk_size = prefill_chunk_size
        self.batch_size = batch_size
        self.max_pending = batch_size * 4 if max_pending is None else max_pending
        if type(self.max_pending) is not int or self.max_pending < batch_size:
            raise ValueError("max_pending must be at least batch_size")
        self.engine = engine
        self.model = engine.model
        config = self.model.config
        self.device = self.model.get_device()
        self.cache_options = dict(
            num_heads=config.n_kv_head,
            num_layers=config.n_layer,
            head_dim=config.attention_head_dim,
            dtype=self.model.compute_dtype,
            device=self.device,
        )
        if hasattr(self.model, "kv_cache_options"):
            self.cache_options.update(self.model.kv_cache_options())
        else:
            if hasattr(self.model, "kv_cache_layers"):
                self.cache_options["kv_layers"] = self.model.kv_cache_layers()
            self.cache_options["latent"] = getattr(config, "use_mla", False) or getattr(
                config, "dsa_mla", False
            )
        self.bos = engine.tokenizer.get_bos_token_id()
        self.eos = engine.tokenizer.encode_special("<|assistant_end|>")
        self.pending = {}
        self.active = {}
        self._ids = count()
        if (
            type(pool_bytes) is not int
            or pool_bytes < 0
            or any(
                v is not None and (type(v) is not int or v < 1)
                for v in (cache_budget, total_cache_budget, token_budget)
            )
        ):
            raise ValueError("Invalid scheduler budget")
        self.pool_bytes, self.cache_budget, self.token_budget = (
            pool_bytes,
            cache_budget,
            token_budget,
        )
        self.free, self.errors = {}, {}
        self.total_cache_budget = total_cache_budget
        self.pooled_bytes = 0
        self.stats = dict(allocations=0, copy_bytes=0, hits=0, oom=0)
        self.peak_cache_storage_bytes = 0
        template = KVCache(batch_size=1, seq_len=0, **self.cache_options)
        template.max_seq_len = 1
        import math

        self.row_bytes = (
            sum(math.prod(s) for s in template._shapes())
            * template.k_cache.element_size()
        )

        self.kv_dtype = kv_dtype
        if kv_dtype != "none":
            if self.cache_options.get("qsa_paged_cache"):
                raise ValueError("Paged QSA cache does not support KV quantization")
            from nanochat.quantization.cache import row_bytes
            self.row_bytes = row_bytes(config, kv_dtype, self.model.compute_dtype)

    def submit(
        self, tokens, max_tokens, *, submitted_at=None, timeout=None, **settings
    ):
        tokens = tuple(tokens)
        from nanochat.generation_config import validate_prompt_tokens

        validate_prompt_tokens(tokens, self.model.config.vocab_size)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        self.engine.context_policy.check_request(
            len(tokens), max_tokens, model=self.model
        )
        if len(self.pending) + len(self.active) >= self.max_pending:
            raise OverflowError("The generation queue is full")
        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 < timeout < float("inf")
        ):
            raise ValueError("Invalid timeout")
        sampling = Sampling(**settings).bind(self.engine, max_tokens)
        start = time.monotonic() if submitted_at is None else submitted_at
        request_id = next(self._ids)
        self.pending[request_id] = _Request(
            tokens, max_tokens, start, sampling, start + timeout if timeout else None
        )
        return request_id

    def cancel(self, request_id):
        if request_id in self.pending:
            del self.pending[request_id]
            return True
        r = self.active.pop(request_id, None)
        if r:
            self._release(r.cache)
        return r is not None

    @torch.inference_mode()
    def _release(self, cache):
        if cache is None:
            return
        size = self._bytes(cache)
        if size + self.pooled_bytes <= self.pool_bytes:
            cache.reset()
            self.free.setdefault((cache.batch_size, cache.max_seq_len), []).append(
                cache
            )
            self.pooled_bytes += size

    @staticmethod
    def _bytes(cache):
        size = cache.k_cache.nbytes + cache.v_cache.nbytes + cache.cache_seqlens.nbytes
        if hasattr(cache, "ks"):
            size += cache.ks.nbytes + cache.vs.nbytes
        return size

    @staticmethod
    def _storages(caches):
        """Measure resident tensor storage, counting views and aliases once."""
        storages = {}

        def visit(value):
            if torch.is_tensor(value):
                storage = value.untyped_storage()
                if storage.nbytes():
                    storages[value.device, storage.data_ptr()] = storage.nbytes()
            elif isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)

        for cache in caches:
            if cache is None:
                continue
            for name in ("k_cache", "v_cache", "cache_seqlens", "ks", "vs",
                         "prev_embedding", "prev_token", "hybrid", "pending_hybrid"):
                visit(getattr(cache, name, None))
            pages = getattr(cache, "qsa_pages", None)
            if pages is not None:
                visit(pages.index)
                visit(pages.gdn)
        return sum(storages.values())

    def _check_total_storage(self, temporary=None, reserved=0):
        if self.total_cache_budget is None:
            return
        live = [r.cache for r in self.active.values()] + [temporary]
        resident = self._storages([*live, *(c for bucket in self.free.values() for c in bucket)])
        if resident + reserved > self.total_cache_budget and self.free:
            self.clear_pool()
            resident = self._storages(live)
        self.peak_cache_storage_bytes = max(self.peak_cache_storage_bytes, resident)
        if resident + reserved > self.total_cache_budget:
            raise MemoryError("Total request cache storage budget exhausted")

    def clear_pool(self):
        self.free.clear()
        self.pooled_bytes = 0

    def _cache(self, rows, capacity):
        if self.pool_bytes:
            # Bound padding for long prompts close to a power of two.
            stride = min(64, 1 << (capacity - 1).bit_length())
            rounded = min(
                self.engine.context_policy.runtime_max_len,
                ((capacity + stride - 1) // stride) * stride,
            )
            # Do not reject a request solely because of bucket padding.
            if self.cache_budget is None and self.total_cache_budget is None:
                capacity = rounded
            # At the next prefill, reuse the previous decode scratch instead
            # of retaining an extra larger buffer on every request wave.
            if rows > 1 and self.cache_budget is None and self.total_cache_budget is None:
                capacity = min(
                    (n for b, n in self.free if b == rows and n >= capacity),
                    default=capacity,
                )
            bucket = self.free.get((rows, capacity))
            if bucket:
                self.stats["hits"] += 1
                cache = bucket.pop()
                self.pooled_bytes -= self._bytes(cache)
                if not bucket:
                    del self.free[rows, capacity]
                self._check_total_storage(cache)
                return cache
            # A growing gather buffer supersedes its smaller buckets.
            if rows > 1:
                for key in list(self.free):
                    if key[0] == rows and key[1] < capacity:
                        self.pooled_bytes -= sum(self._bytes(c) for c in self.free.pop(key))
        size = self.row_bytes * rows * capacity + 4 * rows
        self._check_total_storage(reserved=size)
        if self.cache_budget is not None:
            live = sum(self._bytes(r.cache) for r in self.active.values())
            if live + size + self.pooled_bytes > self.cache_budget:
                self.clear_pool()
            if live + size > self.cache_budget:
                raise MemoryError("KV budget exhausted")
        self.stats["allocations"] += 1
        if self.kv_dtype != "none":
            from nanochat.quantization.cache import make_cache
            return make_cache(self.model, rows, capacity, self.kv_dtype)
        cache = KVCache(batch_size=rows, seq_len=capacity, **self.cache_options)
        if cache.qsa_paged_cache and (self.cache_budget is not None or self.total_cache_budget is not None):
            # A hard KV budget includes old and new pages during migration.
            # Reserve all admitted pages up front so even a later decode or
            # pooled reuse cannot transiently exceed the checked limit.
            cache.reserve_qsa(0, capacity)
        self._check_total_storage(cache)
        return cache

    def _fail(self, key, error):
        self.cancel(key)
        if isinstance(error, torch.cuda.OutOfMemoryError):
            self.stats["oom"] += 1
            self.clear_pool()
        self.errors[key] = str(error) or type(error).__name__

    def take_errors(self):
        errors, self.errors = self.errors, {}
        return errors

    @torch.inference_mode()
    def tick(self):
        groups = defaultdict(list)
        now = time.monotonic()
        for key, r in [*self.pending.items(), *self.active.items()]:
            if r.deadline is not None and now >= r.deadline:
                self._fail(key, TimeoutError("Request timeout"))
        for key in list(self.pending)[: self.batch_size - len(self.active)]:
            r = self.pending[key]
            try:
                r.cache = self._cache(1, len(r.tokens) + r.limit - 1)
            except MemoryError as exc:
                if self.active:
                    break
                self._fail(key, exc)
                continue
            except torch.cuda.OutOfMemoryError as exc:
                self._fail(key, exc)
                continue
            self.active[key] = self.pending.pop(key)
            r.wait = time.monotonic() - r.submitted
        budget = self.token_budget
        for key, r in list(self.active.items()):
            if budget == 0:
                break
            if r.generated:
                pos = len(r.tokens) + r.generated - 1
                phase, end = "decode", pos + 1
            else:
                pos = r.prefilled
                end = min(
                    len(r.tokens),
                    pos + (self.prefill_chunk_size or len(r.tokens)),
                    pos + (budget or len(r.tokens)),
                )
                phase = "prefill" if end == len(r.tokens) else "chunk"
            groups[phase, pos, end].append((key, r))
            if budget is not None:
                budget -= end - pos
                self.active[key] = self.active.pop(key)
        events = []
        for bounds, requests in groups.items():
            self._advance(bounds, requests, events)
        return events

    def _advance(self, bounds, requests, events):
        phase, pos, end = bounds
        caches = [r.cache for _, r in requests]
        shared = len(caches) > 1
        batch = None
        try:
            batch = self._cache(len(caches), end) if shared else caches[0]
            if shared and pos:
                _gather_cache(batch, caches, pos)
                self._check_total_storage(batch)
                self.stats["copy_bytes"] += self.row_bytes * pos * len(caches)
            inputs = [
                (r.last_token,) if phase == "decode" else r.tokens[pos:end]
                for _, r in requests
            ]
            ids = torch.tensor(inputs, dtype=torch.long, device=self.device)
            logits = self.model(
                ids, kv_cache=batch, logits_mode="none" if phase == "chunk" else "last"
            )
            self._check_total_storage(batch)
        except (ValueError, MemoryError, torch.cuda.OutOfMemoryError) as exc:
            if not shared:
                self._fail(requests[0][0], exc)
                return
            # No individual cache or RNG has been committed. Retry each row once.
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                self.stats["oom"] += 1
            batch = None
            self.clear_pool()
        if batch is None:
            for pair in requests:
                self._advance(bounds, [pair], events)
            return
        fast = None
        if phase != "chunk" and all(r.sampling.greedy for _, r in requests):
            try:
                fast = (
                    _sample_next_token(logits[:, -1], None, 0, None).flatten().tolist()
                )
            except torch.cuda.OutOfMemoryError:
                self.stats["oom"] += 1
                self.clear_pool()
            except ValueError:
                # Recheck rows independently so that invalid logits affect only their owner.
                pass
        for row, (key, r) in enumerate(requests):
            try:
                if phase != "decode":
                    r.prefilled = end
                if phase != "chunk":
                    if fast is None:
                        token, stop, lp, top = r.sampling.draw(
                            logits[row, -1], r.tokens, (self.eos, self.bos)
                        )
                    else:
                        token, stop, lp, top = fast[row], False, None, {}
                    r.generated += 1
                    r.last_token = token
                    elapsed = time.monotonic() - r.submitted
                    if r.generated == 1:
                        r.time_to_first_token = elapsed
                    reason = (
                        "eos"
                        if token == self.eos
                        else "bos"
                        if token == self.bos
                        else "stop"
                        if stop
                        else "length"
                        if r.generated == r.limit
                        else None
                    )
                    event = TokenEvent(
                        key,
                        token,
                        reason,
                        r.time_to_first_token,
                        elapsed,
                        lp,
                        top,
                        r.wait,
                    )
                    if reason:
                        self.cancel(key)
                        events.append(event)
                        continue
                if shared:
                    _scatter_cache(batch, row, r.cache, pos, end)
                    self._check_total_storage(batch)
                    self.stats["copy_bytes"] += self.row_bytes * (end - pos)
                if phase != "chunk":
                    events.append(event)
            except (ValueError, MemoryError, torch.cuda.OutOfMemoryError) as exc:
                self._fail(key, exc)
        if shared:
            self._release(batch)


@dataclass
class InstructionEvent:
    request_id: int
    result: dict
    finish_reason: str


class InstructionBatch:
    """Advance bounded request-local ISN coroutines one model forward per tick."""

    def __init__(self, runtime, batch_size, *, max_pending=None, max_understanding_tokens=32,
                 show_understanding=False):
        if not runtime.resident:
            raise ValueError("Instruction batching requires the GPU-resident runtime")
        self.runtime = runtime
        self.batch_size = batch_size
        self.max_pending = batch_size * 4 if max_pending is None else max_pending
        if type(batch_size) is not int or batch_size < 1 or type(self.max_pending) is not int or self.max_pending < batch_size:
            raise ValueError("Invalid instruction batch limits")
        self.understanding_limit = max_understanding_tokens
        self.show_understanding = show_understanding
        self.pending, self.active, self.errors = {}, {}, {}
        self._ids = count()

    def submit(self, question, max_tokens, *, submitted_at=None, timeout=None):
        import math
        if not isinstance(question, str) or not question.strip() or type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Expected a question and a positive execution budget")
        if timeout is not None and (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Invalid timeout")
        if len(self.pending) + len(self.active) >= self.max_pending:
            raise OverflowError("The instruction queue is full")
        start = time.monotonic() if submitted_at is None else submitted_at
        key = next(self._ids)
        self.pending[key] = (question, max_tokens, start + timeout if timeout is not None else None)
        return key

    def cancel(self, key):
        if key in self.pending:
            del self.pending[key]
            return True
        entry = self.active.pop(key, None)
        if entry:
            entry[0].close()
        return entry is not None

    def take_errors(self):
        errors, self.errors = self.errors, {}
        return errors

    @torch.inference_mode()
    def tick(self):
        events = []

        def advance(key, coroutine, logits):
            try:
                self.active[key] = (coroutine, coroutine.send(logits))
            except StopIteration as done:
                self.active.pop(key, None)
                events.append(InstructionEvent(key, done.value, done.value["status"]))
            except (ValueError, torch.OutOfMemoryError) as error:
                self.active.pop(key, None)
                self.errors[key] = str(error)

        for key in list(self.pending)[:self.batch_size - len(self.active)]:
            question, limit, deadline = self.pending.pop(key)
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                self.errors[key] = "timeout"
                continue
            coroutine = self.runtime.request(question, max_understanding_tokens=self.understanding_limit,
                                             max_execution_tokens=limit, timeout=remaining,
                                             show_understanding=self.show_understanding)
            advance(key, coroutine, None)
        groups = defaultdict(list)
        for key, (_, work) in self.active.items():
            groups[work.position, work.ids.size(1)].append((key, work))
        for (position, length), rows in groups.items():
            try:
                if len(rows) == 1:
                    work = rows[0][1]
                    logits = self.runtime.forward(work.ids, work.cache, position)
                else:
                    batch = self.runtime.cache(position + length, len(rows))
                    for _, work in rows:
                        work.cache.expected_position = None if self.runtime.strict_cache else position
                        try:
                            if work.cache.check_capacity(length) != position:
                                raise ValueError("ISN request position differs from its scheduled batch")
                        finally:
                            work.cache.expected_position = None
                    _gather_cache(batch, [work.cache for _, work in rows], position)
                    inputs = torch.cat([work.ids for _, work in rows])
                    logits = self.runtime.forward(inputs, batch, position)
                    for i, (_, work) in enumerate(rows):
                        _scatter_cache(batch, i, work.cache, position, position + length)
                for i, (key, _) in enumerate(rows):
                    advance(key, self.active[key][0], logits[i:i+1])
            except torch.OutOfMemoryError:
                for key, _ in rows:
                    if self.cancel(key):
                        self.errors[key] = "out_of_memory"
            except ValueError as error:
                for key, _ in rows:
                    if self.cancel(key):
                        self.errors[key] = str(error)
        return events


def _gather_cache(batch, caches, position):
    if any(cache.state_owner is not caches[0].state_owner for cache in caches):
        raise ValueError("Cannot batch caches from different models")
    if batch.qsa_paged_cache:
        batch.reserve_qsa(0, batch.max_seq_len)
        for cache in caches:
            cache.qsa_pages.check_stream()
    batch.state_owner = caches[0].state_owner
    for row, cache in enumerate(caches):
        batch.k_cache[:, row : row + 1, :position].copy_(cache.k_cache[:, :, :position])
        batch.v_cache[:, row : row + 1, :position].copy_(cache.v_cache[:, :, :position])
        if hasattr(batch, "ks"):
            batch.ks[:, row : row + 1, :position].copy_(cache.ks[:, :, :position])
            batch.vs[:, row : row + 1, :position].copy_(cache.vs[:, :, :position])
    batch.cache_seqlens.fill_(position)
    previous = [cache.prev_embedding for cache in caches]
    if any(v is None for v in previous) and not all(v is None for v in previous):
        raise ValueError("Cannot batch mixed embedding cache layouts")
    batch.prev_embedding = None if previous[0] is None else torch.cat(previous)
    if caches[0].prev_token is not None:
        batch.prev_token = torch.cat([cache.prev_token for cache in caches])
    batch.hybrid = {
        layer: tuple(
            torch.cat(parts)
            for parts in zip(*(cache.hybrid[layer] for cache in caches), strict=True)
        )
        for layer in caches[0].hybrid
    }


def _scatter_cache(batch, row, cache, start, end):
    rows = slice(row, row + 1)
    if cache.qsa_paged_cache:
        cache.reserve_qsa(start, end)
    cache.k_cache[:, :, start:end].copy_(batch.k_cache[:, rows, start:end])
    cache.v_cache[:, :, start:end].copy_(batch.v_cache[:, rows, start:end])
    if hasattr(batch, "ks"):
        cache.ks[:, :, start:end].copy_(batch.ks[:, rows, start:end])
        cache.vs[:, :, start:end].copy_(batch.vs[:, rows, start:end])
    cache.cache_seqlens.fill_(end)
    cache.state_owner = batch.state_owner
    cache.prev_embedding = (
        None if batch.prev_embedding is None else batch.prev_embedding[rows].clone()
    )
    cache.prev_token = (
        None if batch.prev_token is None else batch.prev_token[rows].clone()
    )
    states = {}
    for layer, state in batch.hybrid.items():
        if cache.qsa_paged_cache and layer in cache.layer_slots:
            # Each request still owns its prefix. Scatter only new complete
            # blocks and the small unfinished tail from the shared workspace.
            keys = cache.hybrid[layer][0] if start else state[0][rows, :0]
            keys = cache.append_qsa_index(layer, keys, state[0][rows, keys.size(1):])
            states[layer] = (keys, *(value[rows].clone() for value in state[1:]))
        else:
            states[layer] = tuple(value[rows].clone() for value in state)
    cache.hybrid = states
