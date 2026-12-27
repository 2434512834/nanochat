from importlib.util import find_spec

import torch

from nanochat.training_routes.experts import SparseExperts


def capability_reasons(model, args, profile, device, distributed):
    """Describe unsupported routes before any grouped-kernel setup."""
    layers = [m for m in model.modules() if isinstance(m, SparseExperts)]
    grouped = None
    fusion = None
    if not layers:
        grouped = "no routed expert layers"
    for i, layer in enumerate(layers):
        weight = layer.experts[0].c_fc.weight
        if layer.sharded or getattr(layer, "cross_rank", False):
            grouped = grouped or f"layer {i} uses cross-device routing"
        elif (not 2 <= layer.total_experts <= 16 or any(d % 64 for d in weight.shape)):
            grouped = grouped or f"layer {i} needs 2–16 experts and 64-aligned projections"
        if layer.k > 2 or layer.shared is not None or weight.size(1) > 8192:
            fusion = fusion or f"layer {i} needs top-k <= 2, no shared expert and width <= 8192"
    if grouped is None:
        if device.type != "cuda" or not torch.version.cuda or model.compute_dtype not in (torch.float16, torch.bfloat16):
            grouped = "grouped projections require CUDA FP16/BF16"
        elif find_spec("triton") is None:
            grouped = "Triton is unavailable"
        elif not getattr(args, "fp8", False):
            for i, layer in enumerate(layers):
                rows = args.device_batch_size * model.config.sequence_len * layer.k
                probe = torch.empty((1, layer.experts[0].c_fc.in_features),
                                    device=device, dtype=model.compute_dtype).expand(rows, -1)
                # The execution flag is installed by configure after policy resolves.
                previous = layer.grouped
                try:
                    layer.grouped = True
                    if not layer._can_group(probe):
                        grouped = f"layer {i} does not support grouped kernel execution"
                        break
                finally:
                    layer.grouped = previous
        else:
            grouped = "FP8 projections are incompatible with grouped kernels"
    return dict(grouped_gemm=grouped, moe_fusion=fusion or grouped,
                tune_gemm=grouped or ("requires a known single-GPU profile" if profile is None or distributed else None))


def configure(model, args, profile, device, distributed, *, required_tune=True):
    enabled = any(getattr(args, key) == "on" for key in ("grouped_gemm", "moe_fusion", "tune_gemm"))
    if not model.config.experts and not enabled:
        return dict(expert_layers=0, grouped=0, fused=0, gemm={})
    layers = [m for m in model.modules() if isinstance(m, SparseExperts)]
    grouped, fused, trials = 0, 0, {}
    tune_unavailable = None
    if not layers and enabled:
        raise ValueError("MoE optimizations require routed expert layers")
    if args.tune_gemm == "on" and (profile is None or distributed):
        raise ValueError("--tune-gemm=on requires a known single-GPU profile")
    for i, m in enumerate(layers):
        m.gemm_tile = None
        m.require_grouped = args.grouped_gemm == "on"
        m.require_fusion = m.fused = args.moe_fusion == "on"
        if not m.require_grouped:
            m.grouped = False
            continue
        weight = m.experts[0].c_fc.weight
        rows = args.device_batch_size * model.config.sequence_len * m.k
        probe = torch.empty((1, weight.size(1)), device=device, dtype=model.compute_dtype).expand(rows, -1)
        m.grouped = (find_spec("triton") is not None
                     and 1 < m.total_experts <= 16 and all(d % 64 == 0 for d in weight.shape))
        if m.sharded or getattr(m, "cross_rank", False) or not m._can_group(probe):
            raise ValueError(f"--grouped-gemm=on unavailable on expert layer {i}: "
                             f"shape={tuple(weight.shape)}, experts={m.total_experts}, "
                             f"dtype={model.compute_dtype}, device={device}. Check Triton, "
                             "single-device projections, 2-16 experts and 64-aligned dimensions")
        grouped += 1
        if m.fused and (m.k > 2 or m.shared is not None or weight.size(1) > 8192):
            raise ValueError(f"--moe-fusion=on unavailable on expert layer {i}: "
                             "requires top-k <= 2, no shared expert and width <= 8192")
        fused += int(m.fused)
        if args.tune_gemm == "on":
            from .tiles import tune
            key = f"{m.total_experts}x{weight.size(0)}x{weight.size(1)}"
            if key not in trials:
                tile, timings = tune(m, profile, rows, model.compute_dtype, device)
                if not timings or "skipped" in timings or len(timings) < 2:
                    reason = (timings or {}).get("skipped", "fewer than two validated candidates")
                    if required_tune:
                        raise ValueError(f"--tune-gemm=on failed for {key}: {reason}")
                    tune_unavailable = reason
                    args.tune_gemm = "off"
                    for layer in layers:
                        layer.gemm_tile = None
                    continue
                trials[key] = {"tile": tile, "probe_ms": timings}
            m.gemm_tile = trials[key]["tile"]
    return dict(expert_layers=len(layers), grouped=grouped, fused=fused,
                gemm=trials if tune_unavailable is None else {},
                **({"tune_unavailable": tune_unavailable} if tune_unavailable is not None else {}))
