"""Probe real grouped forward and dX kernels once per expert shape before capture."""
import statistics

import torch


@torch.no_grad()
def tune(layer, profile, rows, dtype, device):
    from nanochat.training_routes.grouped_linear import _apply
    from triton.runtime.errors import OutOfResources

    n, k = layer.experts[0].c_fc.weight.shape
    count = len(layer.experts)
    rows = min(rows, 4096)
    baseline = (64, 64)
    # Keep temporary allocations bounded, including for large production FFNs.
    if 2 * (count*n*k + 6*rows*(n+k)) > min(384 << 20, torch.cuda.mem_get_info(device)[0] // 4):
        return baseline, {"skipped": "probe memory budget"}
    rng = torch.Generator(device=device).manual_seed(31415)

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=rng, dtype=dtype)

    weights = tuple(rand(n, k) for _ in range(count))
    x, dy = rand(rows, k), rand(rows, n)
    ends = torch.arange(1, count + 1, device=device) * rows // count
    ref = [_apply(a, weights, ends, t, baseline) for a, t in ((x, False), (dy, True))]
    times = {}
    for tile in profile.tiles:
        if n % tile[1] or k % tile[1]:
            continue
        try:
            outputs = [_apply(a, weights, ends, t, tile) for a, t in ((x, False), (dy, True))]
            if not all(torch.isfinite(y).all() and torch.allclose(y, z, atol=.02, rtol=.02)
                       for y, z in zip(outputs, ref, strict=True)):
                continue
            samples = []
            for _ in range(3):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(4):
                    _apply(x, weights, ends, False, tile)
                    _apply(dy, weights, ends, True, tile)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / 4)
            times[tile] = statistics.median(samples)
        except OutOfResources:
            if tile == baseline:
                raise
    if baseline not in times:
        raise RuntimeError("Grouped GEMM reference produced non-finite values")
    best = min(times, key=times.get)
    if times[best] >= .97 * times[baseline]:
        best = baseline
    return best, {f"{m}x{n}": round(ms, 4) for (m, n), ms in times.items()}
