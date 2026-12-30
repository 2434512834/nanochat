"""Request-local, page-granular storage for GDN + QSA inference."""

import torch


def resolve_qsa_paged_cache(model, requested=None):
    """Resolve a request or stage override against the inference loader default."""
    enabled = getattr(model, "inference_qsa_paged_cache", False) if requested is None else requested
    if type(enabled) is not bool:
        raise ValueError("QSA Paged Cache must be enabled or disabled explicitly")
    if enabled and getattr(model.config, "qsa_budget", None) is None:
        raise ValueError("QSA Paged Cache requires a GDN+QSA model")
    return enabled


class QSAPages:
    """Keep pages contiguous for indexed attention. Growth may move the prefix.

    Only the suffix is writable. GPT commits lengths and recurrent states after
    the final layer, so a failed forward can retry at the previous position.
    """

    page_size = 128

    def __init__(self, device, limit):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.stream = self._stream()
        # Meta tensors describe worst-case capacity to offline memory planners.
        self.capacity = limit if self.device.type == "meta" else 0
        self.index = {}
        self.gdn = {}

    def _stream(self):
        if self.device.type == "cuda":
            return torch.cuda.current_stream(self.device).cuda_stream
        return None

    def check_stream(self):
        if self.stream != self._stream():
            raise RuntimeError("QSA pages must stay on the creating CUDA stream")
        if self.stream is not None:
            with torch.cuda.device(self.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("QSA pages do not support CUDA Graph capture")

    def reset(self):
        self.check_stream()
        self.index.clear()
        self.gdn.clear()

    def reserve(self, cache, pos, end):
        self.check_stream()
        if torch.is_grad_enabled():
            raise ValueError("Paged QSA cache requires inference_mode or no_grad")
        if (type(pos) is not int or type(end) is not int or
                not 0 <= pos <= self.capacity or not pos <= end <= cache.max_seq_len):
            raise ValueError("QSA cache position exceeds capacity")
        if end - pos > 1:
            # Chunk scans produce fresh state. Keep only the committed buffer
            # (via cache.hybrid) until that scan has succeeded.
            self.gdn.clear()
        if end <= self.capacity:
            return
        rounded = ((end + self.page_size - 1) // self.page_size) * self.page_size
        capacity = min(cache.max_seq_len, max(rounded, 2 * self.capacity))
        # Publish both buffers together. Never copy unwritten tail positions.
        shape = cache._shapes(capacity)[0]
        with torch.inference_mode(False):
            keys = cache.k_cache.new_empty(shape)
            values = cache.v_cache.new_empty(shape)
        if pos:
            keys[:, :, :pos].copy_(cache.k_cache[:, :, :pos])
            values[:, :, :pos].copy_(cache.v_cache[:, :, :pos])
        cache.k_cache, cache.v_cache = keys, values
        self.capacity = capacity

    def append_index(self, layer, keys, new):
        """Return a view of just the completed blocks. Tails stay in hybrid."""
        size = keys.size(1)
        end = size + new.size(1)
        if end > self.capacity // 4:
            raise ValueError("QSA block count exceeds allocated token pages")
        storage = self.index.get(layer)
        dtype = torch.promote_types(keys.dtype, new.dtype)
        if storage is None or end > storage.size(1) or storage.dtype != dtype:
            with torch.inference_mode(False):
                storage = new.new_empty((new.size(0), self.capacity // 4, new.size(2)), dtype=dtype)
        # Prefix forks, batch gathers and speculative rollback can replace the
        # committed view. In that case the new source of truth is keys.
        if size and keys.data_ptr() != storage.data_ptr():
            storage[:, :size].copy_(keys)
        storage[:, size:end].copy_(new)
        self.index[layer] = storage
        return storage[:, :end]

    def gdn_output(self, layer, state, history):
        """Ping-pong recurrent outputs so a failed decode never mutates state."""
        buffers = self.gdn.setdefault(layer, [])
        for output in buffers:
            if output[0] is not state:
                return output
        with torch.inference_mode(False):
            output = (torch.empty_like(state), history.new_empty((history.size(0), 4, history.size(2))))
        buffers.append(output)
        return output


def qsa_memory_bytes(cache):
    """Count live tensor storages once, including spare pages and work buffers.

    Excludes allocator overhead, model-owned RoPE tables and transient kernels.
    """
    if cache.k_cache.device.type == "meta":
        raise ValueError("QSA memory accounting requires materialized tensors")
    sizes = dict(token_kv=0, index=0, gdn_state=0, other=0)
    seen = set()

    def add(category, tensors):
        for tensor in tensors:
            if tensor is None:
                continue
            storage = tensor.untyped_storage()
            address = (tensor.device, storage.data_ptr())
            if address not in seen:
                sizes[category] += storage.nbytes()
                seen.add(address)

    add("token_kv", (cache.k_cache, cache.v_cache))
    for states in (cache.hybrid, cache.pending_hybrid):
        for layer, tensors in states.items():
            category = "other" if layer < 0 else {4: "index", 2: "gdn_state"}.get(len(tensors), "other")
            add(category, tensors)
    if cache.qsa_paged_cache:
        add("index", cache.qsa_pages.index.values())
        for buffers in cache.qsa_pages.gdn.values():
            for output in buffers:
                add("gdn_state", output)
    add("other", (cache.cache_seqlens, cache.prev_token, cache.prev_embedding))
    return sizes
