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


@torch.inference_mode()
def probe_residual_gates(model, inputs, *, document_ids=None, reset_document_positions=False, threshold=.05):
    """Measure four-stream gate activation and saturation on an eager probe."""
    from nanochat.residual import StreamGate
    from nanochat.training_routes.continual import evaluating

    if not 0 < threshold < .5:
        raise ValueError("Gate saturation threshold must be between 0 and 0.5")
    measurements, hooks = {}, []

    def record(name, mode):
        def observe(_, args, value):
            logits = value.float().reshape(-1, 4, value.size(-1) // 4)
            gate = (logits / 4 if mode == "write" else logits).sigmoid()
            saturated = (gate <= threshold) | (gate >= 1 - threshold)
            measurements[name + "." + mode] = torch.stack((gate.mean((0, 2)), saturated.float().mean((0, 2))))
        return observe

    try:
        for name, layer in model.named_modules():
            if isinstance(layer, StreamGate):
                hooks.append(layer.up.register_forward_hook(record(name, "read")))
                if layer.inject is not None:
                    hooks.append(layer.inject.register_forward_hook(record(name, "write")))
        if not hooks:
            raise ValueError("Residual gate probe requires four-stream gated residual layers")
        with evaluating(model):
            model(inputs, logits_mode="hidden", document_ids=document_ids,
                  reset_document_positions=reset_document_positions)
    finally:
        for hook in hooks:
            hook.remove()
    totals = torch.stack(list(measurements.values())).tolist()
    return {name: {"mean": mean, "saturation": saturated}
            for name, (mean, saturated) in zip(measurements, totals, strict=True)}
