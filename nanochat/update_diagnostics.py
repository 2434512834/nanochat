"""Low-frequency, explicitly sampled parameter-update diagnostics."""

from __future__ import annotations

import math

import torch

from nanochat.residual import DepthMixer, StreamGate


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


@torch.no_grad()
def capture_learned_gate_updates(model):
    """Sample up to 64 x 64 entries per gate before the optimizer modifies it.

    BASE unscales gradients first. Muon reduces and clips inside step(), so the
    full matrix gradient norm here describes this rank's contribution only.
    """
    captured = {}
    for name, layer in model.named_modules():
        if isinstance(layer, DepthMixer) and layer.mode == "learned":
            gate = layer.gate
            stride = math.ceil(gate.size(0) / 64)
            sample = gate.detach()[::stride, ::stride]
            # Leave missing-gradient rejection to the optimizer's collective preflight.
            norm = None if gate.grad is None else torch.linalg.vector_norm(gate.grad, dtype=torch.float64)
            captured[name + ".gate"] = (sample, sample.clone(), norm)
    return captured


def _gain_percentiles(gain):
    # torch.quantile rejects more than 2**24 elements. Compute the same
    # linearly interpolated ranks with integer indices for long probes.
    ordered = gain.flatten().sort().values
    values = []
    for percentile in (5, 50, 95):
        index, remainder = divmod((ordered.numel() - 1) * percentile, 100)
        value = ordered[index]
        if remainder:
            value = torch.lerp(value, ordered[index + 1], remainder / 100)
        values.append(value)
    return values


def _learned_gate_report(measurements, captured):
    fields = ("gain_mean", "gain_p05", "gain_p50", "gain_p95", "saturation_low",
              "saturation_high", "block_delta_to_input_norm")
    if captured is not None:
        if captured.keys() != measurements.keys():
            raise ValueError("Learned gate update samples do not match the probed layers")
        fields += ("local_preclip_grad_norm", "sampled_update_norm", "sampled_update_ratio")
        for name, (after, before, grad_norm) in captured.items():
            if grad_norm is None:
                raise ValueError(f"Missing local gradient for {name}")
            change = torch.linalg.vector_norm(after.double() - before)
            size = torch.linalg.vector_norm(before, dtype=torch.float64).clamp_min(1e-12)
            updates = torch.stack((grad_norm, change, change / size))
            measurements[name] = torch.cat((measurements[name], updates))
    # Transfer all scalar summaries together, never the activations or full matrices.
    totals = torch.stack(list(measurements.values())).tolist()
    report = {}
    for name, values in zip(measurements, totals, strict=True):
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError(f"Nonfinite learned residual gate diagnostic for {name}")
        report[name] = dict(zip(fields, values, strict=True))
        if captured is not None:
            report[name]["sampled_values"] = captured[name][0].numel()
    return report


@torch.inference_mode()
def probe_residual_gates(model, inputs, *, document_ids=None, reset_document_positions=False,
                         threshold=.05, learned_updates=None):
    """Probe one eager evaluation after the update. BASE logs the rank-zero row.

    Learned gates report the actual gain in [0, 2]. Saturation refers to the
    bottom and top threshold fractions of that range. The block delta is
    measured before gating, over all tokens and channels of the probe.
    """
    from nanochat.training_routes.continual import evaluating

    if not 0 < threshold < .5:
        raise ValueError("Gate saturation threshold must be between 0 and 0.5")
    measurements, hooks = {}, []
    learned = False

    def record_learned(name):
        def observe(_, args, value):
            x, output = args
            _, gain = value
            gain = gain.float()
            delta = torch.linalg.vector_norm(output.double() - x)
            baseline = torch.linalg.vector_norm(x, dtype=torch.float64).clamp_min(1e-12)
            measurements[name] = torch.stack((
                gain.mean(), *_gain_percentiles(gain),
                (gain <= 2 * threshold).float().mean(),
                (gain >= 2 * (1 - threshold)).float().mean(),
                delta / baseline,
            ))
        return observe

    def record(name, mode):
        def observe(_, args, value):
            logits = value.float().reshape(-1, 4, value.size(-1) // 4)
            gate = (logits / 4 if mode == "write" else logits).sigmoid()
            saturated = (gate <= threshold) | (gate >= 1 - threshold)
            measurements[name + "." + mode] = torch.stack((gate.mean((0, 2)), saturated.float().mean((0, 2))))
        return observe

    try:
        for name, layer in model.named_modules():
            if isinstance(layer, DepthMixer) and layer.mode == "learned":
                learned = True
                hooks.append(layer.register_forward_hook(record_learned(name + ".gate")))
            elif isinstance(layer, StreamGate):
                hooks.append(layer.up.register_forward_hook(record(name, "read")))
                if layer.inject is not None:
                    hooks.append(layer.inject.register_forward_hook(record(name, "write")))
        if not hooks:
            raise ValueError("Residual gate probe requires learned or four-stream gated residual layers")
        with evaluating(model):
            model(inputs, logits_mode="hidden", document_ids=document_ids,
                  reset_document_positions=reset_document_positions)
    finally:
        for hook in hooks:
            hook.remove()
    if learned:
        return _learned_gate_report(measurements, learned_updates)
    totals = torch.stack(list(measurements.values())).tolist()
    return {name: {"mean": mean, "saturation": saturated}
            for name, (mean, saturated) in zip(measurements, totals, strict=True)}
