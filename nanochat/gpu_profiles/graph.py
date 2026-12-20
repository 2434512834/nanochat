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


def graph_blocker(model, args, device, distributed):
    """Only capture single-device static training. Keep the optimizer outside."""
    from nanochat.training_routes.experts import SparseExperts
    if getattr(args, "cuda_graph", None) == "off":
        return "disabled by --cuda-graph"
    if device.type != "cuda" or distributed or args.fp8 or args.continual_config:
        return "requires single GPU without FP8 or continual training"
    cfg = model.config
    if model.attention_backend not in ("sdpa", "fa2", "fa3"):
        return "requires FA2, FA3 or SDPA"
    if cfg.attention_variant or cfg.dsa_top_k or cfg.qsa_budget:
        if getattr(args, "independent_documents", True) or not all(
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

    def __init__(self, model, options, scaler=None):
        self.model = model
        self.options = options
        self.scaler = scaler
        self.graph = None
        self.warmups = 0
        self.replays = 0
        self.fallbacks = 0
        self.routing = []
        self.stream = _capture_stream()

    def _step(self, x, y, divisor, options):
        total = self.model(x, y, loss_reduction="sum", **options)
        loss = total / divisor
        if self.scaler is not None:
            loss = self.scaler.scale(loss)
        loss.backward()
        return total.detach()

    def __call__(self, x, y, divisor, documents=None, reset=False):
        options = dict(self.options)
        if documents is not None:
            options.update(document_ids=documents, reset_document_positions=reset)
            if self.model.attention_backend == "fa2":
                # nonzero has a dynamic result size. Form offsets before capture,
                # extending the cumulative lengths with zero-length sequences.
                starts = torch.ones_like(documents, dtype=torch.bool)
                starts[:, 1:] = documents[:, 1:] != documents[:, :-1]
                from nanochat.attention.fa2_train import packed_offsets
                offsets = packed_offsets(starts)
                options["_packed_offsets"] = offsets
        if self.warmups < 3:
            self.warmups += 1
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                total = self._step(x, y, divisor, options)
            current.wait_stream(self.stream)
            return total
        if self.graph is None:
            from nanochat.training_routes.experts import SparseExperts
            self.documents = documents.clone() if documents is not None else None
            self.reset = reset
            if documents is not None:
                options["document_ids"] = self.documents
            if "_packed_offsets" in options:
                self.offsets = offsets.new_full(((len(offsets) // 64 + 1) * 64 + 1,), documents.numel())
                self.offsets[:len(offsets)].copy_(offsets)
                options["_packed_offsets"] = self.offsets
            for layer in self.model.modules():
                if isinstance(layer, SparseExperts) and (layer.monitor or layer.bias_rate):
                    if layer.pending_counts is None:
                        layer.pending_counts = x.new_zeros(layer.total_experts, dtype=torch.long)
                    self.routing.append((layer, layer.pending_counts))
            self.x, self.y = x.clone(), y.clone()
            self.divisor = divisor
            self.graph = torch.cuda.CUDAGraph()
            # Pre-existing .grad buffers make AccumulateGrad add in-place on replay.
            self.buffers = []
            for p in self.model.parameters():
                if p.requires_grad:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    self.buffers.append((p, p.grad))
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.total = self._step(self.x, self.y, divisor, options)
        if (x.shape != self.x.shape or y.shape != self.y.shape or divisor != self.divisor
                or (documents is None) != (self.documents is None) or reset != self.reset
                or (documents is not None and documents.shape != self.documents.shape)
                or ("_packed_offsets" in options and len(offsets) > len(self.offsets))):
            if getattr(self.model, "require_graph", False):
                raise RuntimeError("--cuda-graph=on cannot replay this batch: shape, divisor, "
                                   "document policy or packed offset capacity changed")
            self.fallbacks += 1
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
        return self.total.clone()
