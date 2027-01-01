"""Shared attention KV cache storage and layout."""

import torch


class KVCache:
    """
    KV cache shared by the attention backends.

    Each layer exposes (B, T, H, D) cache tensors to flash_attn_with_kvcache.
    The backend writes keys and values in-place. GPT advances cache_seqlens
    after the final layer.
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype, *,
                 latent=False, kv_layers=None, single_kv_head=False, qsa_paged_cache=False):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # Pre-allocate cache tensors: (n_layers, B, T, H, D)
        self.latent = latent
        # CSA2 and SparseMQA share one physical head across all query heads.
        # Keep n_heads as the logical model dimension for compatibility checks.
        if type(single_kv_head) is not bool or (latent and single_kv_head):
            raise ValueError("Single-head KV storage requires a non-latent cache")
        self.single_kv_head = single_kv_head
        self.kv_layers = tuple(range(num_layers) if kv_layers is None else kv_layers)
        if tuple(sorted(set(self.kv_layers))) != self.kv_layers or any(
                i < 0 or i >= num_layers for i in self.kv_layers):
            raise ValueError("Invalid KV layer selection")
        self.layer_slots = {layer: slot for slot, layer in enumerate(self.kv_layers)}
        if type(qsa_paged_cache) is not bool or (qsa_paged_cache and (latent or single_kv_head)):
            raise ValueError("QSA pages require non-latent KV storage")
        self.qsa_paged_cache = qsa_paged_cache
        if qsa_paged_cache:
            from nanochat.attention.qsa_cache import QSAPages
            self.qsa_pages = QSAPages(device, seq_len)
            key_shape, value_shape = self._shapes(self.qsa_pages.capacity)
        else:
            key_shape, value_shape = self._shapes()
        self.k_cache = torch.zeros(key_shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(value_shape, device=device, dtype=dtype)
        # FlashAttention uses int32 sequence lengths.
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # Previous token's normalized embedding for smear (set by model forward pass)
        self.prev_embedding = None
        self.prev_token = None
        self.state_owner = None
        self.control_level = None
        self.hybrid = {}
        self.pending_hybrid = {}

    def reset(self):
        """Reset cache to empty state."""
        if self.qsa_paged_cache:
            self.qsa_pages.reset()
        self.cache_seqlens.zero_()
        self.prev_embedding = None
        self.prev_token = None
        self.state_owner = None
        self.control_level = None
        self.hybrid.clear()
        self.pending_hybrid.clear()

    def get_pos(self):
        """Get current position (assumes all batch elements at same position)."""
        return self.validate_layout()

    def _shapes(self, capacity=None):
        base = (len(self.kv_layers), self.batch_size, self.max_seq_len if capacity is None else capacity)
        if self.latent:
            return (*base, 1, self.n_heads * self.head_dim // 4), (*base, 1, 2 * max(1, self.head_dim // 4))
        return (base + (1 if self.single_kv_head else self.n_heads, self.head_dim),) * 2

    def reserve_qsa(self, pos, end):
        """Reserve up to end using the caller's validated prefix length pos."""
        if self.qsa_pages.capacity and end > self.qsa_pages.capacity and pos != self.validate_layout():
            raise ValueError("QSA page migration requires the committed prefix length")
        self.qsa_pages.reserve(self, pos, end)

    def append_qsa_index(self, layer_idx, keys, new):
        return self.qsa_pages.append_index(layer_idx, keys, new)

    def qsa_memory_bytes(self):
        from nanochat.attention.qsa_cache import qsa_memory_bytes
        return qsa_memory_bytes(self)

    def _read_position(self):
        if self.batch_size == 1:
            return self.cache_seqlens.item()
        positions = self.cache_seqlens.tolist()
        if positions.count(positions[0]) != self.batch_size:
            raise ValueError("KV cache positions must be equal and within capacity")
        return positions[0]

    def validate_layout(self):
        """Validate the cache tensors and return their shared valid length."""
        if self.batch_size < 1 or self.n_layers < 1 or self.max_seq_len < 0:
            raise ValueError("Invalid KV cache dimensions")
        if self.qsa_paged_cache:
            self.qsa_pages.check_stream()
            expected = self._shapes(self.qsa_pages.capacity)
        else:
            expected = self._shapes()
        if (self.k_cache.shape, self.v_cache.shape) != expected:
            raise ValueError("KV cache tensor shapes do not match their recorded dimensions")
        if self.k_cache.device != self.v_cache.device or self.k_cache.dtype != self.v_cache.dtype:
            raise ValueError("K and V cache device/dtype must match")
        if (self.cache_seqlens.shape != (self.batch_size,)
                or self.cache_seqlens.dtype != torch.int32
                or self.cache_seqlens.device != self.k_cache.device):
            raise ValueError("cache_seqlens must be int32 (batch_size,) on the cache device")
        # Read the positions once. Comparing on CUDA after reading row 0
        # would require a second host wait for every batched forward.
        pos = self._read_position()
        if not 0 <= pos <= self.max_seq_len or (self.qsa_paged_cache and pos > self.qsa_pages.capacity):
            raise ValueError("KV cache positions must be equal and within capacity")
        return pos

    def check_capacity(self, num_tokens):
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError("num_tokens must be a non-negative integer")
        pos = self.validate_layout()
        if pos + num_tokens > self.max_seq_len:
            raise ValueError(f"KV cache capacity exceeded: pos={pos}, new={num_tokens}, capacity={self.max_seq_len}")
        return pos

    def get_layer_cache(self, layer_idx):
        """Return (k_cache, v_cache) views for a specific layer."""
        slot = self.layer_slots[layer_idx]
        return self.k_cache[slot], self.v_cache[slot]

    def advance(self, num_tokens, *, _validated_pos=None):
        """Advance the cache position by num_tokens."""
        if _validated_pos is None:
            _validated_pos = self.check_capacity(num_tokens)
        else:
            # GPT validated the device positions once before any layer wrote.
            # All layers share this position until the final layer advances it.
            if (isinstance(num_tokens, bool) or not isinstance(num_tokens, int)
                    or num_tokens < 0):
                raise ValueError("num_tokens must be a non-negative integer")
            if (isinstance(_validated_pos, bool) or not isinstance(_validated_pos, int)
                    or not 0 <= _validated_pos <= self.max_seq_len
                    or _validated_pos + num_tokens > self.max_seq_len):
                raise ValueError("Validated KV cache position exceeds capacity")
        if self.qsa_paged_cache and _validated_pos + num_tokens > self.qsa_pages.capacity:
            raise ValueError("Cannot advance beyond allocated QSA pages")
        self.cache_seqlens += num_tokens

    def prefill(self, other):
        """
        Copy cached KV from another cache into this one.
        Used when we do batch=1 prefill and then want to generate multiple samples in parallel.
        """
        if not isinstance(other, KVCache):
            raise TypeError("prefill source must be a KVCache")
        if self.validate_layout() != 0 or self.prev_embedding is not None:
            raise ValueError("Cannot prefill a non-empty KV cache")
        other_pos = other.validate_layout()
        if (self.kv_layers != other.kv_layers or self.latent != other.latent or self.single_kv_head != other.single_kv_head
                or self.n_layers != other.n_layers or self.n_heads != other.n_heads
                or self.head_dim != other.head_dim or self.max_seq_len < other_pos):
            raise ValueError("Incompatible KV cache dimensions for prefill")
        if other.batch_size not in (1, self.batch_size):
            raise ValueError("Source batch must be one row or match destination batch")
        if (self.k_cache.device != other.k_cache.device or self.k_cache.dtype != other.k_cache.dtype):
            raise ValueError("Source and destination cache device/dtype must match")
        state = self._copy_prefix_state(other)
        if self.qsa_paged_cache:
            self.reserve_qsa(0, other_pos)
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        self.state_owner = other.state_owner
        self.control_level = other.control_level
        self.hybrid, self.prev_token, self.prev_embedding = state

    def _copy_prefix_state(self, other):
        """Stage auxiliary tensors before touching the destination so OOM is retryable."""
        if other.prev_embedding is not None:
            prev = other.prev_embedding
            dtype = getattr(self, "compute_dtype", self.k_cache.dtype)
            if (prev.ndim != 3 or prev.shape[:2] != (other.batch_size, 1)
                    or prev.device != self.k_cache.device or prev.dtype != dtype):
                raise ValueError("Invalid source prev_embedding for prefill")
        if other.prev_token is not None and (other.prev_token.shape != (other.batch_size, 1)
                                             or other.prev_token.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Invalid source prev_token for prefill")

        def copy_rows(item):
            # Only a single-row source can be broadcast to multiple requests.
            if not item.ndim or item.size(0) != other.batch_size or item.device != self.k_cache.device:
                raise ValueError("Invalid source state batch or device for prefill")
            return item.expand(self.batch_size, *item.shape[1:]).clone()

        hybrid = {layer: tuple(copy_rows(item) for item in state) for layer, state in other.hybrid.items()}
        prev_token = None if other.prev_token is None else copy_rows(other.prev_token)
        prev_embedding = None if other.prev_embedding is None else copy_rows(other.prev_embedding)
        return hybrid, prev_token, prev_embedding


def model_cache_options(model, *, qsa_paged_cache=False):
    """Resolve the cache layout shared by single-request and continuous decode."""
    config = model.config
    head_dim = getattr(config, "attention_head_dim", None)
    if head_dim is None:
        head_dim = config.n_embd // config.n_head
    options = {
        "num_heads": config.n_kv_head,
        "num_layers": config.n_layer,
        "head_dim": head_dim,
    }
    if hasattr(model, "kv_cache_options"):
        options.update(model.kv_cache_options())
    else:
        if hasattr(model, "kv_cache_layers"):
            options["kv_layers"] = model.kv_cache_layers()
        if getattr(config, "use_mla", False) or getattr(config, "dsa_mla", False):
            options["latent"] = True
    if qsa_paged_cache:
        if model.training:
            raise ValueError("QSA Paged Cache requires an eval model")
        options["qsa_paged_cache"] = True
    return options
