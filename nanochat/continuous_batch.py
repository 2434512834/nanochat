"""Continuous greedy decoding for independent native requests at shared cache positions."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import count
import time

import torch

from nanochat.engine import KVCache, _sample_next_token


@dataclass(frozen=True)
class TokenEvent:
    request_id: int
    token_id: int
    finish_reason: str | None
    time_to_first_token: float
    elapsed_seconds: float


@dataclass
class _Request:
    tokens: tuple[int, ...]
    limit: int
    submitted: float
    cache: KVCache | None = None
    prefilled: int = 0
    generated: int = 0
    last_token: int | None = None
    time_to_first_token: float = field(default=0., init=False)


class ContinuousBatch:
    """Single-owner scheduler. Admit or cancel requests between GPU batches."""

    def __init__(self, engine, batch_size, *, max_pending=None, prefill_chunk_size=None):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if prefill_chunk_size is not None and (type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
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
        self.cache_options = dict(num_heads=config.n_kv_head, num_layers=config.n_layer,
                                  head_dim=config.attention_head_dim, dtype=self.model.compute_dtype,
                                  device=self.device)
        if hasattr(self.model, "kv_cache_options"):
            self.cache_options.update(self.model.kv_cache_options())
        else:
            if hasattr(self.model, "kv_cache_layers"):
                self.cache_options["kv_layers"] = self.model.kv_cache_layers()
            self.cache_options["latent"] = getattr(config, "use_mla", False) or getattr(config, "dsa_mla", False)
        self.bos = engine.tokenizer.get_bos_token_id()
        self.eos = engine.tokenizer.encode_special("<|assistant_end|>")
        self.pending = {}
        self.active = {}
        self._ids = count()

    def submit(self, tokens, max_tokens, *, submitted_at=None):
        tokens = tuple(tokens)
        from nanochat.generation_config import validate_prompt_tokens
        validate_prompt_tokens(tokens, self.model.config.vocab_size)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        self.engine.context_policy.check_request(len(tokens), max_tokens, model=self.model)
        if len(self.pending) + len(self.active) >= self.max_pending:
            raise OverflowError("The generation queue is full")
        request_id = next(self._ids)
        self.pending[request_id] = _Request(tokens, max_tokens, time.monotonic() if submitted_at is None else submitted_at)
        return request_id

    def cancel(self, request_id):
        if request_id in self.pending:
            del self.pending[request_id]
            return True
        return self.active.pop(request_id, None) is not None

    def _cache(self, rows, capacity):
        return KVCache(batch_size=rows, seq_len=capacity, **self.cache_options)

    @torch.inference_mode()
    def tick(self):
        """Advance each request by one chunk or decode step. Partial chunks emit no events."""
        groups = defaultdict(list)
        vacant = self.batch_size - len(self.active)
        for request_id in list(self.pending)[:vacant]:
            request = self.pending.pop(request_id)
            request.cache = self._cache(1, len(request.tokens) + request.limit - 1)
            self.active[request_id] = request
        for request_id, request in self.active.items():
            if request.generated:
                position = len(request.tokens) + request.generated - 1
                key = ("decode", position, position + 1)
            else:
                length = len(request.tokens)
                end = min(request.prefilled + (self.prefill_chunk_size or length), length)
                # Equal spans can mix partial and final chunks. Only final chunks sample.
                key = ("prefill" if end == length else "chunk", request.prefilled, end)
            groups[key].append((request_id, request))

        events = []
        for (phase, position, end), requests in groups.items():
            if phase == "decode":
                inputs = [(request.last_token,) for _, request in requests]
            else:
                inputs = [request.tokens[position:end] for _, request in requests]
            caches = [request.cache for _, request in requests]
            if len(caches) == 1:
                batch = caches[0]
            else:
                batch = self._cache(len(caches), end)
                if position:
                    _gather_cache(batch, caches, position)
            ids = torch.tensor(inputs, dtype=torch.long, device=self.device)
            if phase == "chunk":
                self.model(ids, kv_cache=batch, logits_mode="none")
                for row, (_, request) in enumerate(requests):
                    if len(caches) > 1:
                        _scatter_cache(batch, row, request.cache, position, end)
                    request.prefilled = end
                continue
            logits = self.model(ids, kv_cache=batch, logits_mode="last")[:, -1]
            proposed = _sample_next_token(logits, None, 0, None).flatten().tolist()
            finished_at = time.monotonic()
            for row, ((request_id, request), token) in enumerate(zip(requests, proposed, strict=True)):
                if phase == "prefill":
                    request.prefilled = end
                request.generated += 1
                request.last_token = token
                elapsed = finished_at - request.submitted
                if request.generated == 1:
                    request.time_to_first_token = elapsed
                reason = ("eos" if token == self.eos else "bos" if token == self.bos
                          else "length" if request.generated == request.limit else None)
                if reason:
                    del self.active[request_id]
                elif len(caches) > 1:
                    _scatter_cache(batch, row, request.cache, position, end)
                events.append(TokenEvent(request_id, token, reason, request.time_to_first_token, elapsed))
        return events


def _gather_cache(batch, caches, position):
    if any(cache.state_owner is not caches[0].state_owner for cache in caches):
        raise ValueError("Cannot batch caches from different models")
    batch.state_owner = caches[0].state_owner
    for row, cache in enumerate(caches):
        batch.k_cache[:, row:row + 1, :position].copy_(cache.k_cache[:, :, :position])
        batch.v_cache[:, row:row + 1, :position].copy_(cache.v_cache[:, :, :position])
    batch.cache_seqlens.fill_(position)
    previous = [cache.prev_embedding for cache in caches]
    if any(v is None for v in previous) and not all(v is None for v in previous):
        raise ValueError("Cannot batch mixed embedding cache layouts")
    batch.prev_embedding = None if previous[0] is None else torch.cat(previous)
    if caches[0].prev_token is not None:
        batch.prev_token = torch.cat([cache.prev_token for cache in caches])
    batch.hybrid = {layer: tuple(torch.cat(parts) for parts in zip(*(cache.hybrid[layer] for cache in caches), strict=True))
                    for layer in caches[0].hybrid}


def _scatter_cache(batch, row, cache, start, end):
    rows = slice(row, row + 1)
    cache.k_cache[:, :, start:end].copy_(batch.k_cache[:, rows, start:end])
    cache.v_cache[:, :, start:end].copy_(batch.v_cache[:, rows, start:end])
    cache.cache_seqlens.fill_(end)
    cache.state_owner = batch.state_owner
    cache.prev_embedding = None if batch.prev_embedding is None else batch.prev_embedding[rows].clone()
    cache.prev_token = None if batch.prev_token is None else batch.prev_token[rows].clone()
    cache.hybrid = {layer: tuple(value[rows].clone() for value in state) for layer, state in batch.hybrid.items()}
