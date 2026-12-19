"""Base training FA2 paths. Import CUDA extensions only when selected."""
import torch


def training_backend(config, device, dtype, requested):
    if requested:
        return requested
    if config.dsa_top_k is not None or config.qsa_budget is not None or config.attention_variant:
        return "sdpa"
    if torch.device(device).type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return "fa2"
    return "sdpa"


def validate_mode(config, backend, mode, stride, independent, fp8=False):
    if mode == "full":
        return
    if backend != "fa2" or config.use_mla or config.attention_variant or config.dsa_top_k or config.qsa_budget:
        raise ValueError("Segmented FA2 requires the fa2 backend and MHA/GQA")
    if independent:
        raise ValueError("Segmented FA2 needs continuous sequences (--no-independent-documents). "
                         "Keep --fa2-mode full for isolated packed documents.")
    if "S" in config.window_pattern.upper() or stride < 1:
        raise ValueError("Segmented FA2 requires full windows and a positive --fa2-chunk-size")
    if mode == "merged-graph":
        if config.n_embd // config.n_head % 8:
            raise ValueError("Merged FA2 requires head_dim divisible by 8")
        if fp8:
            raise ValueError("Merged graphs require non-FP8 training")
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward, _wrapped_flash_attn_backward
        if not callable(_wrapped_flash_attn_forward) or not callable(_wrapped_flash_attn_backward):
            raise RuntimeError("Missing FA2 forward/backward bindings")


@torch.compiler.disable
def packed_offsets(starts):
    # Each row starts a new sequence, even if the document IDs repeat.
    offsets = starts.flatten().nonzero().flatten().int()
    return torch.cat((offsets, offsets.new_tensor([starts.numel()])))


@torch.compiler.disable
def packed_fa2(q, k, v, offsets, window_size):
    from flash_attn import flash_attn_varlen_func
    t = q.size(1)
    out = flash_attn_varlen_func(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                                 offsets, offsets, t, t, causal=True, window_size=window_size)
    return out.view_as(q)


def segmented_fa2(q, k, v, mode, stride):
    if mode == "merged-graph":
        return PrefixForward.apply(q, k, v, stride)
    from flash_attn import flash_attn_func
    return torch.cat([flash_attn_func(q[:, i:i+stride], k[:, :i+stride], v[:, :i+stride], causal=True)
                      for i in range(0, q.size(1), stride)], dim=1)


class PrefixForward(torch.autograd.Function):
    """No dropout, unrestricted causal attention, aligned heads. One full backward."""
    @staticmethod
    def forward(ctx, q, k, v, stride):
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward
        outputs, stats = [], []
        scale = q.size(-1) ** -0.5
        for start in range(0, q.size(1), stride):
            end = start + stride
            y, lse, _, rng = _wrapped_flash_attn_forward(
                q[:, start:end], k[:, :end], v[:, :end], 0., scale, True, -1, -1, 0., None, False)
            outputs.append(y)
            stats.append(lse)
        out = torch.cat(outputs, 1)
        ctx.save_for_backward(q, k, v, out, torch.cat(stats, -1), rng)
        return out

    @staticmethod
    def backward(ctx, dy):
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_backward
        q, k, v, out, lse, rng = ctx.saved_tensors
        dq, dk, dv = [torch.empty_like(x) for x in (q, k, v)]
        _wrapped_flash_attn_backward(dy.contiguous(), q, k, v, out, lse, dq, dk, dv,
                                     0., q.size(-1) ** -0.5, True, -1, -1, 0., None, False, rng_state=rng)
        return dq, dk, dv, None


def graph_blocker(model, args, device, distributed):
    """Only capture single-device static training. Keep the optimizer outside."""
    import os
    from nanochat.training_routes.experts import SparseExperts
    if os.getenv("NANOCHAT_CUDA_GRAPH", "1") == "0":
        return "disabled by NANOCHAT_CUDA_GRAPH"
    if device.type != "cuda" or distributed or args.fp8 or args.continual_config:
        return "requires single GPU without FP8 or continual training"
    cfg = model.config
    if (cfg.use_mla or cfg.attention_variant or cfg.dsa_top_k or cfg.qsa_budget
            or model.attention_backend not in ("sdpa", "fa2")):
        return "requires FA2 or SDPA MHA/GQA"
    for layer in model.modules():
        if isinstance(layer, SparseExperts):
            probe = torch.empty((1, cfg.n_embd), dtype=model.compute_dtype, device=device)
            if layer.sharded or not layer._can_group(probe):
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
        self.stream = torch.cuda.Stream()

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
