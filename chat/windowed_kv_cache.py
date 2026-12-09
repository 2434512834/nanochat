"""Separate physical page pools for full-history and pure sliding-window layers."""

from chat.kv_cache import KVPagePool, PagedKVBatchView


class WindowedKVPagePool:
    """Keep full history for layers that can still attend to the prefix.

    The local pool keeps at most one page of extra committed history per
    request. During an append it must also accommodate the entire new chunk.
    """

    def __init__(self, model, *, num_pages, local_num_pages, page_size, device, dtype):
        config = model.config
        local_layers = {}
        full_layers = {}
        left_windows = []
        blocks = model.transformer.h
        for layer_idx, block in enumerate(blocks):
            left, right = block.attn.window_size
            if left >= 0 and right == 0 and not block.attn.global_attention_tokens:
                local_layers[layer_idx] = len(local_layers)
                left_windows.append(left)
            else:
                full_layers[layer_idx] = len(full_layers)
        if len(blocks) != config.n_layer or not local_layers or not full_layers:
            raise ValueError("local KV pages require both pure sliding-window and full-history layers")
        self.num_layers = config.n_layer
        self.local_layers = local_layers
        self.full_layers = full_layers
        self.left_window = max(left_windows)
        options = {
            "page_size": page_size,
            "num_kv_heads": config.n_kv_head,
            "head_dim": config.n_embd // config.n_head,
            "device": device,
            "dtype": dtype,
        }
        self.full_pool = KVPagePool(num_layers=len(full_layers), num_pages=num_pages, **options)
        self.local_pool = KVPagePool(
            num_layers=len(local_layers), num_pages=local_num_pages, **options,
        )

    @property
    def allocated_pages(self):
        return self.full_pool.allocated_pages

    @property
    def storage_nbytes(self):
        return self.full_pool.storage_nbytes + self.local_pool.storage_nbytes

    @property
    def scale_nbytes(self):
        return 0

    def new_request(self, request_id=None):
        full = self.full_pool.new_request(request_id)
        return WindowedKVHandle(self, full, self.local_pool.new_request(full.request_id))


class WindowedKVHandle:
    """One owner of the full history and the local-layer suffix of a request."""

    def __init__(self, pool, full, local):
        self.pool = pool
        self.full = full
        self.local = local

    @property
    def request_id(self):
        return self.full.request_id

    @property
    def length(self):
        return self.full.length

    @property
    def pending(self):
        return self.full.pending or self.local.pending

    def _ensure_idle(self):
        self.full._ensure_idle()
        self.local._ensure_idle()

    def fork(self, request_id=None):
        self._ensure_idle()
        full = self.full.fork(request_id)
        try:
            local = self.local.fork(full.request_id)
        except BaseException:
            full.close()
            raise
        return WindowedKVHandle(self.pool, full, local)

    def close(self):
        self.local.close()
        self.full.close()

    def __enter__(self):
        self._ensure_idle()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class WindowedPagedKVBatchView(PagedKVBatchView):
    """Use full-history positions for RoPE and suffix-relative positions for local SDPA."""

    def __init__(self, handles):
        handles = tuple(handles)
        if not handles:
            raise ValueError("handles must not be empty")
        self.windowed_pool = handles[0].pool
        if any(handle.pool is not self.windowed_pool for handle in handles):
            raise ValueError("all handles must belong to the same windowed pool")
        self.local_handles = tuple(handle.local for handle in handles)
        self.local_view = None
        super().__init__(handle.full for handle in handles)
        self.n_layers = self.windowed_pool.num_layers

    def prepare_append(self, num_tokens):
        super().prepare_append(num_tokens)
        try:
            self.local_view = PagedKVBatchView(self.local_handles)
            self.local_view.prepare_append(num_tokens)
        except BaseException:
            self.abort_append()
            raise

    def get_attention_layer(self, layer_idx, *, window_size, global_tokens):
        if layer_idx in self.windowed_pool.full_layers:
            return self, self.windowed_pool.full_layers[layer_idx]
        left, right = window_size
        if global_tokens or right != 0 or not 0 <= left <= self.windowed_pool.left_window:
            raise ValueError("a rolling KV layer can only read its configured causal window")
        if self.local_view is None:
            raise RuntimeError("local KV attention requires a pending append")
        return self.local_view, self.windowed_pool.local_layers[layer_idx]

    def advance(self, num_tokens):
        if self.local_view is None:
            raise RuntimeError("advance requires prepare_append first")
        # Stage both groups before publishing either one. If staging fails,
        # GPT can still abort the entire append and retain the previous prefix.
        full_commit = self._stage_advance(num_tokens)
        local_commit = self.local_view._stage_advance(num_tokens)
        self._publish_advance(full_commit)
        self.local_view._publish_advance(local_commit)
        self.local_view = None
        for handle in self.local_handles:
            handle._retain_suffix(self.windowed_pool.left_window)

    def abort_append(self):
        try:
            if self.local_view is not None:
                self.local_view.abort_append()
        finally:
            self.local_view = None
            super().abort_append()
