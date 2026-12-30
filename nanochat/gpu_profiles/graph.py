"""Capture a fixed-shape training microstep on a single GPU."""
from threading import local

import torch


_capture_streams = local()


def _capture_stream():
    # cuBLAS workspaces and allocator segments are stream-specific. Reuse the
    # side stream across sequential captures, including after a model reload.
    device = torch.cuda.current_device()
    if not hasattr(_capture_streams, "by_device"):
        _capture_streams.by_device = {}
    streams = _capture_streams.by_device
    if device not in streams:
        streams[device] = torch.cuda.Stream(device=device)
    return streams[device]


def _static_input(tensor):
    # Preserve the row pitch of shifted token views. In particular, changing
    # a strided float input to contiguous changes CUDA dropout's mask mapping
    # even for the same generator state and number of random draws.
    if (tensor.ndim == 2 and tensor.stride(1) == 1
            and tensor.stride(0) > tensor.size(1)):
        return torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype,
                                   device=tensor.device).copy_(tensor)
    return tensor.clone()


def _batch_layout(inputs, targets, documents):
    return tuple((value.shape, value.dtype, value.device, value.stride()) if value is not None else None
                 for value in (inputs, targets, documents))


def graph_blocker(model, args, device, distributed):
    """Only capture single-device static training. Keep the optimizer outside."""
    from nanochat.training_routes.experts import SparseExperts
    if getattr(args, "cuda_graph", None) == "off":
        return "disabled by --cuda-graph"
    if device.type != "cuda" or distributed or args.fp8 or args.continual_config:
        return "requires single GPU without FP8 or continual training"
    cfg = model.config
    if model.attention_backend not in ("sdpa", "sdpa-auto", "sdpa-math", "sdpa-flash",
                                       "sdpa-efficient", "sdpa-fa2", "fa2", "fa3"):
        return "requires FA2, FA3 or a supported SDPA backend"
    if getattr(cfg, "index_refresh_threshold", None) is not None:
        return "dynamic IndexCache refresh uses variable-size selection; use --cuda-graph off"
    if cfg.attention_variant or cfg.dsa_top_k or cfg.qsa_budget:
        if getattr(args, "independent_documents", False) or not all(
            getattr(block.attn, "full_sequence_backend", None) for block in model.transformer.h
        ):
            return "hybrid attention requires continuous input and a full-sequence backend"
    for layer in model.modules():
        if isinstance(layer, SparseExperts):
            tokens = getattr(args, "device_batch_size", 1) * cfg.sequence_len * layer.k
            width = layer.experts[0].c_fc.in_features
            probe = torch.empty((1, width), dtype=model.compute_dtype, device=device).expand(tokens, -1)
            if layer.sharded or getattr(layer, "cross_rank", False) or not layer._can_group(probe):
                return "requires GPU-only grouped expert dispatch"
    return None


class GraphedTrainStep:
    """Capture forward/backward only. Keep optimizer, metrics and data loading eager."""

    def __init__(self, model, options, *, single_backward=False,
                 preserve_none=False, isolated_warmup=False, eager_warmups=3):
        self.model = model
        self.options = options
        self.single_backward = single_backward
        self.preserve_none = preserve_none
        self.eager_warmups = 0 if isolated_warmup else eager_warmups
        self.inactive = set()
        self.outputs = []
        self.offset_count = None
        self.offsets = None
        if single_backward:
            self.trainable = tuple(p for p in model.parameters() if p.requires_grad)
        self.graph = None
        self.warmups = 0
        self.replays = 0
        self.fallbacks = 0
        self.last_fallback_reason = None
        self.routing = []
        self.stream = _capture_stream()

    def _step(self, x, y, divisor, options):
        total = self.model(x, y, loss_reduction="sum", **options)
        if isinstance(total, tuple):
            loss, components = total
            (loss / divisor).backward()
            return loss.detach(), components
        loss = total / divisor
        loss.backward()
        return total.detach()

    def _warmup(self, x, y, divisor, options):
        self.warmups += 1
        total = self._step(x, y, divisor, options)
        if self.preserve_none and not self.single_backward and self.warmups == 3:
            # A static graph can only reuse the dependency set it captured.
            self.inactive = {p for p in self.model.parameters() if p.requires_grad and p.grad is None}
        return total

    def _static_packed_offsets(self, offsets, token_count):
        # FA2 accepts repeated terminal offsets. Dynamo must see the same
        # capacity during warmup and capture, regardless of the document mix.
        capacity = token_count + 1
        if self.offsets is None or self.offsets.numel() != capacity:
            self.offsets = offsets.new_empty(capacity)
        self.offsets.fill_(token_count)
        self.offsets[:offsets.numel()].copy_(offsets)
        return self.offsets

    @property
    def offset_capacity(self):
        return self.offsets.numel() if self.offsets is not None else None

    def __call__(self, x, y, divisor, documents=None):
        if self.single_backward and any(p.grad is not None for p in self.trainable):
            raise RuntimeError("Single-backward replay requires zero_grad(set_to_none=True) before each call")
        options = dict(self.options)
        if documents is not None:
            options["document_ids"] = documents
            if self.model.attention_backend == "fa2":
                # nonzero has a dynamic result size. Form offsets before capture,
                # extending the cumulative lengths with zero-length sequences.
                starts = torch.ones_like(documents, dtype=torch.bool)
                starts[:, 1:] = documents[:, 1:] != documents[:, :-1]
                from nanochat.attention.fa2_train import packed_offsets
                offsets = packed_offsets(starts)
                self.offset_count = offsets.numel()
                options["_packed_offsets"] = offsets
        if self.warmups < 3:
            warmup_options = options
            if "_packed_offsets" in options:
                warmup_options = {**options, "_packed_offsets": self._static_packed_offsets(offsets, documents.numel())}
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            isolate = self.warmups >= self.eager_warmups
            with torch.cuda.stream(self.stream):
                if isolate:
                    # Recreate only the missing side-stream warmups without
                    # changing which real batches execute eagerly on resume.
                    from nanochat.training_routes.experts import SparseExperts

                    saved = [(p, p.grad) for p in self.model.parameters() if p.requires_grad]
                    routing = [(layer, layer.pending_counts) for layer in self.model.modules()
                               if isinstance(layer, SparseExperts)]
                    for layer, _ in routing:
                        layer.pending_counts = None
                    with torch.random.fork_rng(devices=[x.device]):
                        try:
                            for _ in range(3 - self.warmups):
                                self.model.zero_grad(set_to_none=True)
                                self._warmup(x, y, divisor, warmup_options)
                        finally:
                            for p, grad in saved:
                                p.grad = grad
                            for layer, counts in routing:
                                layer.pending_counts = counts
                else:
                    total = self._warmup(x, y, divisor, warmup_options)
            current.wait_stream(self.stream)
            if not isolate:
                return total
        if self.graph is None:
            from nanochat.training_routes.experts import SparseExperts
            self.documents = documents.clone() if documents is not None else None
            if documents is not None:
                options["document_ids"] = self.documents
            if "_packed_offsets" in options:
                options["_packed_offsets"] = self._static_packed_offsets(offsets, documents.numel())
            else:
                self.offsets = self.offset_count = None
            for layer in self.model.modules():
                if isinstance(layer, SparseExperts) and (layer.monitor or layer.bias_rate):
                    if layer.pending_counts is None:
                        layer.pending_counts = x.new_zeros(layer.total_experts, dtype=torch.long)
                    self.routing.append((layer, layer.pending_counts))
            self.x, self.y = _static_input(x), _static_input(y)
            self.batch_layout = _batch_layout(x, y, documents)
            self.divisor = divisor
            # A longer eager evaluation can replace the model's rotary buffers.
            # Replay still reads the original (unchanged) prefix by address.
            if getattr(getattr(self.model, "config", None), "qsa_dynamic_rope", False):
                self.rotary_tables = (self.model.cos, self.model.sin)
            self.graph = torch.cuda.CUDAGraph()
            # Accumulation requires a pre-existing destination for every add.
            # One backward per update can instead write directly to graph-owned
            # outputs, provided the caller starts with absent gradients.
            self.buffers = []
            if not self.single_backward:
                for p in self.model.parameters():
                    if p.requires_grad and p not in self.inactive:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        self.buffers.append((p, p.grad))
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.total = self._step(self.x, self.y, divisor, options)
            if any(p.grad is not None for p in self.inactive):
                raise RuntimeError("Graph dependency set changed after warmup")
            if self.single_backward:
                for p in self.trainable:
                    if p.grad is None:
                        if self.preserve_none:
                            continue
                        # Legacy callers request explicit zero gradients.
                        self.buffers.append((p, torch.zeros_like(p)))
                    else:
                        self.outputs.append((p, p.grad))
        packed = options.get("_packed_offsets")
        if (_batch_layout(x, y, documents) != self.batch_layout or divisor != self.divisor
                or (packed is None) != (self.offsets is None)
                or (packed is not None and self.offset_capacity is not None and packed.numel() > self.offset_capacity)):
            reason = "batch shape, dtype, device, stride, divisor, or document layout changed"
            if getattr(self.model, "require_graph", False):
                raise RuntimeError(f"--cuda-graph=on cannot replay this batch: {reason}")
            self.fallbacks += 1
            self.last_fallback_reason = reason
            return self._step(x, y, divisor, options)
        if documents is not None:
            self.documents.copy_(documents)
            if "_packed_offsets" in options:
                self.offsets.fill_(documents.numel())
                self.offsets[:len(offsets)].copy_(offsets)
        # finish_routing clears pending_counts at optimizer boundaries. Replay
        # executes CUDA kernels only, so reattach their destination explicitly.
        for layer, buf in self.routing:
            if layer.pending_counts is None:
                buf.zero_()
            elif layer.pending_counts is not buf:
                buf.copy_(layer.pending_counts)
            layer.pending_counts = buf
        # Replay writes to the captured addresses but cannot reassign .grad.
        for p, buf in self.outputs:
            p.grad = buf
        clear_grads = []
        for p, buf in self.buffers:
            if p.grad is None:
                clear_grads.append(buf)
                p.grad = buf
            elif p.grad is not buf:
                buf.copy_(p.grad)
                p.grad = buf
        if clear_grads:
            torch._foreach_zero_(clear_grads)
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        self.replays += 1
        if isinstance(self.total, tuple):
            return tuple(value.clone() for value in self.total)
        return self.total.clone()
