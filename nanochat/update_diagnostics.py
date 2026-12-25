"""Low-frequency, explicitly sampled parameter-update diagnostics."""

from __future__ import annotations

import math

import torch


def capture_update_probe(optimizer, *, values_per_group: int = 1024) -> list[tuple[int, str, torch.Tensor, torch.Tensor]]:
    """Copy one parameter prefix per group before an optimizer update.

    This sample is intentionally small; it is a diagnostic, not a bound on all
    parameter updates. Retain each parameter so noncontiguous tensors are
    re-read after the update even when reshape had to allocate a copy.
    """
    if values_per_group < 1:
        raise ValueError("values_per_group must be positive")
    captured = []
    for index, group in enumerate(optimizer.param_groups):
        if not group["params"]:
            continue
        parameter = group["params"][0]
        view = parameter.detach().reshape(-1)[:values_per_group]
        if view.numel():
            captured.append((index, group.get("kind", "unknown"), parameter, view.float().clone()))
    return captured


@torch.no_grad()
def summarize_update_probe(captured) -> dict:
    """Return sampled ||p_after-p_before||/max(||p_before||, 1e-12) per group."""
    # One device-to-host copy per device instead of two blocking .item()
    # calls per optimizer group. Keep all reductions in their original dtype.
    batches = {}
    for index, kind, parameter, before in captured:
        after = parameter.detach().reshape(-1)[:before.numel()].float()
        change = torch.linalg.vector_norm(after - before)
        norm = torch.linalg.vector_norm(before)
        row = torch.stack((norm, change, change / norm.clamp_min(1e-12)))
        batches.setdefault(before.device, []).append((index, kind, before.numel(), row))
    groups = []
    for batch in batches.values():
        values = torch.stack([entry[-1] for entry in batch]).tolist()
        for (index, kind, size, _), (norm, change, ratio) in zip(batch, values, strict=True):
            finite = all(map(math.isfinite, (norm, change, ratio)))
            groups.append(dict(group_index=index, kind=kind, sampled_values=size, finite=finite,
                               parameter_norm=norm if finite else None, update_norm=change if finite else None,
                               update_ratio=ratio if finite else None))
    groups.sort(key=lambda entry: entry["group_index"])
    return {"groups": groups, "all_finite": all(group["finite"] for group in groups)}


def __getattr__(name):
    # Keep existing probe clients working without loading research code in SFT.
    if name in {"capture_learned_gate_updates", "probe_residual_gates", "_gain_percentiles"}:
        from nanochat.experiments import gate_diagnostics
        return getattr(gate_diagnostics, name)
    raise AttributeError(name)
