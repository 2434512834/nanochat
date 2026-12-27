"""Reference equal-position KV store, no persistent floating shadow."""

import torch
from nanochat.engine import KVCache
from . import QuantizationConfig
from .codec import encode, decode


def _limit(model):
    from nanochat.context_policy import resolve_context_policy

    return (
        getattr(model, "context_policy", None) or resolve_context_policy(model.config)
    ).runtime_max_len


class PackedCache(KVCache):
    def __init__(self, model, batch, capacity, kind, block=False):
        from nanochat.attention_common import CausalSelfAttention

        if kind not in ("int8", "int4", "e4m3", "e5m2") or not all(
            type(b.attn) is CausalSelfAttention for b in model.transformer.h
        ):
            raise ValueError("Native dense KV only")
        if model.training or not 0 < capacity <= _limit(model):
            raise ValueError("Cache requires eval and a valid context")
        cfg = model.config
        self._allocate(
            batch,
            cfg.n_kv_head,
            capacity,
            cfg.attention_head_dim,
            cfg.n_layer,
            model.get_device(),
            model.compute_dtype,
            kind,
            block,
        )

    @classmethod
    def for_qwen(cls, model, batch, capacity, kind, *, block=False):
        cfg = model.config
        if (
            model.training
            or cfg.model_type != "qwen3"
            or getattr(cfg, "sliding_window", None)
            or kind not in ("int4", "int8", "e4m3", "e5m2")
            or not 0 < capacity <= cfg.max_position_embeddings
        ):
            raise ValueError("Expected a full-attention Qwen3 eval cache")
        cache = cls.__new__(cls)
        cache._allocate(
            batch,
            cfg.num_key_value_heads,
            capacity,
            cfg.head_dim,
            cfg.num_hidden_layers,
            model.device,
            model.dtype,
            kind,
            block,
        )
        return cache

    def _allocate(self, batch, heads, capacity, width, layers, dev, dtype, kind, block):
        self.policy = QuantizationConfig(
            enabled=True,
            method="rtn",
            weight_dtype=kind,
            granularity="block" if block else "channel",
        )
        self.compute_dtype = dtype
        super().__init__(
            batch,
            heads,
            capacity,
            width,
            layers,
            "meta",
            torch.float32,
        )
        self.cache_seqlens = torch.zeros(batch, dtype=torch.int32, device=dev)
        shape = self._shapes()[0]
        self.k_cache = torch.zeros(
            shape, device=dev, dtype=torch.int8 if kind == "int8" else torch.uint8
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.ks = torch.ones(
            *shape[:-1], (self.head_dim + 31) // 32 if block else 1, device=dev
        )
        self.vs = torch.ones_like(self.ks)

    def _shapes(self):
        width = (
            (self.head_dim + 1) // 2
            if self.policy.weight_dtype == "int4"
            else self.head_dim
        )
        return (
            (self.n_layers, self.batch_size, self.max_seq_len, self.n_heads, width),
        ) * 2

    def validate_layout(self):
        shape = (
            *self.k_cache.shape[:-1],
            (self.head_dim + 31) // 32 if self.policy.granularity == "block" else 1,
        )
        dtype = torch.int8 if self.policy.weight_dtype == "int8" else torch.uint8
        if self.k_cache.dtype != dtype or any(
            s.shape != shape
            or s.device != self.k_cache.device
            or s.dtype != torch.float32
            for s in (self.ks, self.vs)
        ):
            raise ValueError("Packed KV scale or code layout mismatch")
        return super().validate_layout()

    def get_layer_cache(self, layer_idx):
        raise RuntimeError("Use packed cache writes through dense attention")

    def store_quantized(self, layer, k, v, pos, *, dense_prefill=False):
        if pos is None:
            pos = self.check_capacity(k.size(1))
        end = pos + k.size(1)
        if (
            not 0 <= layer < self.n_layers
            or pos < 0
            or end > self.max_seq_len
            or k.shape != v.shape
            or k.shape != (self.batch_size, k.size(1), self.n_heads, self.head_dim)
        ):
            raise ValueError("Invalid packed cache write")
        outputs = []
        for t, buffer, scale in (
            (k, self.k_cache, self.ks),
            (v, self.v_cache, self.vs),
        ):
            codes, s, _ = encode(t, self.policy)
            buffer[layer, :, pos:end].copy_(codes)
            scale[layer, :, pos:end].copy_(s.reshape_as(scale[layer, :, pos:end]))
            # Initial attention can consume the original prompt directly.
            if dense_prefill and pos == 0:
                outputs.append(t)
                continue
            history = buffer[layer, :, :end]
            scales = scale[layer, :, :end].reshape(-1, scale.size(-1), 1)
            outputs.append(
                decode(
                    history,
                    scales,
                    None,
                    self.head_dim,
                    self.policy,
                    self.compute_dtype,
                )
            )
        return outputs

    def prefill(self, other):
        if (
            not isinstance(other, PackedCache)
            or self.policy != other.policy
            or self.compute_dtype != other.compute_dtype
        ):
            raise ValueError("Incompatible cache formats")
        if (
            self.validate_layout() != 0
            or self.prev_embedding is not None
            or other.batch_size not in (1, self.batch_size)
        ):
            raise ValueError("Invalid prefix destination")
        pos = other.validate_layout()
        if (
            pos > self.max_seq_len
            or (self.n_heads, self.head_dim, self.n_layers)
            != (other.n_heads, other.head_dim, other.n_layers)
            or self.k_cache.device != other.k_cache.device
        ):
            raise ValueError("Incompatible prefix dimensions")
        state = self._copy_prefix_state(other)
        for attr in ("k_cache", "v_cache", "ks", "vs"):
            getattr(self, attr)[:, :, :pos].copy_(getattr(other, attr)[:, :, :pos])
        self.hybrid, self.prev_token, self.prev_embedding = state
        self.state_owner = other.state_owner
        self.control_level = other.control_level
        self.cache_seqlens.fill_(pos)

    def reset(self):
        super().reset()
        self.ks.fill_(1)
        self.vs.fill_(1)
        self.k_cache.zero_()
        self.v_cache.zero_()

    def storage_bytes(self):
        return sum(
            t.nbytes
            for t in (
                self.k_cache,
                self.v_cache,
                self.ks,
                self.vs,
                self.cache_seqlens,
                self.prev_embedding,
                self.prev_token,
            )
            if t is not None
        )


def row_bytes(cfg, kind, dtype):
    """Bytes per row and time position, including independent K/V scales."""
    width = cfg.attention_head_dim
    if kind == "none":
        size = width * dtype.itemsize
    elif kind in ("int8", "int4", "e4m3", "e5m2"):
        size = ((width + 1) // 2 if kind == "int4" else width) + 4
    else:
        raise ValueError("Invalid cache format")
    return 2 * cfg.n_layer * cfg.n_kv_head * size


def make_cache(model, batch, capacity, kind, *, growth_budget=None):
    c = model.config
    if getattr(c, "qsa_paged_cache", False):
        if kind != "none" or growth_budget is not None:
            raise ValueError("QSA pages cannot combine with KV quantization or a separate KV growth policy")
        return KVCache(batch, c.n_kv_head, capacity, c.attention_head_dim, c.n_layer,
                       model.get_device(), model.compute_dtype, **model.kv_cache_options())
    if growth_budget is not None:
        if (
            type(growth_budget) is not int
            or type(capacity) is not int
            or type(batch) is not int
            or batch < 1
            or not 0 < capacity <= _limit(model)
        ):
            raise ValueError("Invalid KV growth policy")
        stride = batch * row_bytes(c, kind, model.compute_dtype)
        if stride * capacity + 4 * batch > growth_budget:
            raise MemoryError("Initial KV allocation exceeds budget")
    if kind != "none":
        cache = PackedCache(model, batch, capacity, kind)
    else:
        cache = KVCache(
            batch,
            c.n_kv_head,
            capacity,
            c.attention_head_dim,
            c.n_layer,
            model.get_device(),
            model.compute_dtype,
        )
    if growth_budget is not None:
        cache.growth = (_limit(model), growth_budget, stride)
    return cache


def grow(cache, pos, required):
    """Commit code/scale buffers together. Budget includes old and new KV storage."""
    limit, budget, stride = cache.growth
    if required > limit:
        raise ValueError("KV cache capacity exceeded: model context limit")
    available = (budget - cache.cache_seqlens.nbytes) // stride - cache.max_seq_len
    if available < required:
        raise MemoryError("KV migration exceeds budget")
    capacity = min(limit, available, max(required, 2 * cache.max_seq_len))
    if cache.k_cache.is_cuda:
        with torch.cuda.device(cache.k_cache.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot grow KV during CUDA Graph capture")
    replacement = {}
    names = (
        ("k_cache", "v_cache", "ks", "vs")
        if isinstance(cache, PackedCache)
        else ("k_cache", "v_cache")
    )
    for name in names:
        old = getattr(cache, name)
        shape = (*old.shape[:2], capacity, *old.shape[3:])
        new = old.new_full(shape, 1 if name in ("ks", "vs") else 0)
        new[:, :, :pos].copy_(old[:, :, :pos])
        replacement[name] = new
    cache.__dict__.update(replacement, max_seq_len=capacity)
