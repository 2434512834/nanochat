"""Low-frequency, explicitly sampled parameter-update diagnostics."""

from __future__ import annotations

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
    groups = []
    for index, kind, parameter, before in captured:
        after = parameter.detach().reshape(-1)[:before.numel()].float()
        finite = bool((torch.isfinite(before).all() & torch.isfinite(after).all()).item())
        ratio = (torch.linalg.vector_norm(after - before) /
                 torch.linalg.vector_norm(before).clamp_min(1e-12)).item() if finite else None
        groups.append({"group_index": index, "kind": kind,
                       "sampled_values": before.numel(), "finite": finite,
                       "update_ratio": ratio})
    return {"groups": groups, "all_finite": all(group["finite"] for group in groups)}


def __getattr__(name):
    # Keep existing probe clients working without loading research code in SFT.
    if name in {"capture_learned_gate_updates", "probe_residual_gates", "_gain_percentiles"}:
        from nanochat.experiments import gate_diagnostics
        return getattr(gate_diagnostics, name)
    raise AttributeError(name)
