from importlib.util import find_spec

import torch

from nanochat.training_routes.experts import SparseExperts


def configure(model, args, profile, device, distributed):
    enabled = any(getattr(args, key) == "on" for key in ("grouped_gemm", "moe_fusion", "tune_gemm"))
    if not model.config.experts and not enabled:
        return dict(expert_layers=0, grouped=0, fused=0, gemm={})
    layers = [m for m in model.modules() if isinstance(m, SparseExperts)]
    grouped, fused, trials = 0, 0, {}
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
                    reason = timings.get("skipped", "fewer than two validated candidates")
                    raise ValueError(f"--tune-gemm=on failed for {key}: {reason}")
                trials[key] = {"tile": tile, "probe_ms": timings}
            m.gemm_tile = trials[key]["tile"]
    return dict(expert_layers=len(layers), grouped=grouped, fused=fused, gemm=trials)
