"""Read-only first-microbatch GAP and rolling anomaly observations."""
import math
import statistics
from contextlib import contextmanager
from itertools import islice

import torch

from nanochat.update_diagnostics import capture_update_probe, summarize_update_probe


def observe(history, values, window=20, alpha=.2, threshold=6.):
    warnings = []
    for name, value in values.items():
        if value is None or not math.isfinite(value):
            warnings.append(name + "/nonfinite")
            continue
        state = history.setdefault(name, dict(ema=value, recent=[]))
        recent = state["recent"]
        if len(recent) >= 5:
            center = statistics.median(recent)
            mad = statistics.median(abs(x-center) for x in recent)
            scale = max(1.4826*mad, .05*abs(center), 1e-12)
            if value > center + threshold*scale or value > state["ema"] + threshold*scale:
                warnings.append(name + "/spike")
            if recent[-4] < recent[-3] < recent[-2] < recent[-1] < value:
                warnings.append(name + "/growth")
        state.update(ema=alpha*value+(1-alpha)*state["ema"], recent=(recent+[value])[-window:])
    return warnings


def loss_spike_context(recent, loss, *, attention, gradient_norm, learning_rates, packed_refs):
    """Describe a sampled spike using the pre-update history and bounded row references."""
    baseline = statistics.median(recent)
    ratio = loss / baseline if baseline > 0 else None
    refs = [{"microbatch": micro, "source": ref.get("source_id") or ref["file"],
             "ref": ref["ref"], "document_offset": ref["document_offset"]}
            for micro, ref in islice(((i, ref) for i, rows in enumerate(packed_refs) for ref in rows), 8)]
    return dict(loss=loss, baseline_median=baseline, history_size=len(recent),
                ratio=ratio if ratio is not None and math.isfinite(ratio) else None,
                attention=attention, global_grad_norm=gradient_norm, learning_rates=learning_rates,
                packed_refs=refs, packed_ref_count=sum(map(len, packed_refs)))


class LayerMonitor:
    def __init__(self, model, history=None):
        self.layers = list(model.transformer.h)
        self.history = {} if history is None else history
        self.stats = {}

    @contextmanager
    def sample(self):
        self.stats = {}
        hooks = []

        def capture(key):
            @torch.no_grad()
            def hook(module, inputs, output):
                value = (output[0] if isinstance(output, tuple) else output).detach().float()
                self.stats[key+"_rms"] = value.square().mean().sqrt()
                self.stats[key+"_max"] = value.abs().amax()
                if key.endswith(".activation"):
                    self.stats[key.replace("activation", "residual_rms")] = inputs[0].float().square().mean().sqrt()
            return hook

        try:
            for i, block in enumerate(self.layers):
                for label, module in (("activation", block), ("attn", block.attn), ("ffn", block.mlp)):
                    hooks.append(module.register_forward_hook(capture(f"{i}.{label}")))
            yield
        finally:
            for hook in hooks:
                hook.remove()

    @torch.no_grad()
    def before_step(self):
        # Reuse parameter-prefix probes for every tensor. Full parameter and
        # pre-clip gradient norms are reduced on device, never copied wholesale.
        groups, self.owners = [], []
        for i, layer in enumerate(self.layers):
            params = [p for p in layer.parameters() if p.requires_grad]
            for p in params:
                groups.append({"params": [p]})
                self.owners.append(i)
            for name, tensors in (("parameter", params), ("gradient", [p.grad for p in params if p.grad is not None])):
                if tensors:
                    self.stats[f"{i}.{name}_norm"] = torch.linalg.vector_norm(torch.stack(
                        [torch.linalg.vector_norm(t, dtype=torch.float32) for t in tensors]))
        from types import SimpleNamespace
        self.snapshot = capture_update_probe(SimpleNamespace(param_groups=groups))

    @torch.no_grad()
    def finish(self, loss, clip, val_loss=None):
        metrics = dict(zip(self.stats, torch.stack(list(self.stats.values())).tolist()))
        groups = summarize_update_probe(self.snapshot)["groups"]
        self.snapshot = None
        alerts = []
        for i in range(len(self.layers)):
            group = [g for g in groups if self.owners[g["group_index"]] == i]
            if not group or not all(g["finite"] for g in group):
                alerts.append(f"{i}.update/nonfinite")
                continue
            change = math.hypot(*(g["update_norm"] for g in group))
            norm = math.hypot(*(g["parameter_norm"] for g in group))
            metrics[f"{i}.sample_update_norm"] = change
            metrics[f"{i}.sample_update_ratio"] = change / max(norm, 1e-12)
            if not change and metrics.get(f"{i}.gradient_norm"):
                alerts.append(f"{i}.stalled")
        metrics.update(loss=loss, clip_fraction=1-float(clip))
        if val_loss is not None:
            metrics["validation_gap"] = val_loss-loss
        alerts.extend(observe(self.history, metrics))
        return dict(metrics={k: v if math.isfinite(v) else None for k, v in metrics.items()}, alerts=alerts)
