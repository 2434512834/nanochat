"""Report per-domain expert use for an existing checkpoint on JSONL text."""
import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.experts import SparseExperts


class RoutingStats:
    def __init__(self, layer):
        self.layer = layer
        self.k = layer.k
        self.counts = None
        self.confidence = self.entropy = 0.

    @torch.no_grad()
    def __call__(self, module, inputs, logits):
        probs, ids = self.layer.select(logits.float())
        values = probs.gather(-1, ids)
        counts = torch.bincount(ids.flatten(), minlength=probs.size(-1))
        self.counts = counts if self.counts is None else self.counts + counts
        self.entropy = self.entropy - torch.special.xlogy(probs, probs).sum()
        self.confidence = self.confidence + values[:, 0].sum()

    def report(self):
        n = self.counts.sum().item() / self.k
        load = self.counts.float() / self.counts.sum()
        return dict(tokens=int(n), counts=self.counts.tolist(), unused_fraction=(load == 0).float().mean().item(),
                    max_to_mean=(load.max()*len(load)).item(), entropy=self.entropy.item()/n,
                    confidence=self.confidence.item()/n)


@torch.no_grad()
def diagnose(model, tokenizer, rows, *, gradients=False):
    layers = {name: m for name, m in model.named_modules() if isinstance(m, SparseExperts)}
    if not layers:
        raise ValueError("Expected a MoE checkpoint")
    domains = {}
    energy = {}
    params = [(name, i, p) for name, layer in layers.items()
              for i, expert in enumerate(layer.experts) for p in expert.parameters() if p.requires_grad]
    for row in rows:
        ids = tokenizer.encode(row["text"])[:model.config.sequence_len]
        if not ids:
            raise ValueError("Empty diagnostic document")
        key = row.get("domain", "all")
        if key not in domains:
            domains[key] = {name: RoutingStats(m) for name, m in layers.items()}
        handles = [m.router.register_forward_hook(domains[key][name]) for name, m in layers.items()]
        try:
            tokens = torch.tensor([ids], device=model.get_device())
            if not gradients:
                model(tokens, logits_mode="hidden")
            else:
                if len(ids) < 2 or not params:
                    raise ValueError("Gradient diagnostics need trainable experts and two or more tokens")
                if key not in energy:
                    energy[key] = {n: tokens.new_zeros(len(m.experts), dtype=torch.float32)
                                   for n, m in layers.items()}
                with torch.enable_grad():
                    loss = model(tokens[:, :-1], targets=tokens[:, 1:])
        finally:
            # Activation checkpointing replays the router during backward.
            for handle in handles:
                handle.remove()
        if gradients:
            # Hooks on later routers run even when requesting only expert gradients.
            # Isolate their in-place counts from any unfinished accumulation window.
            pending = {m: m.pending_counts for m in layers.values() if m.training}
            try:
                for layer in pending:
                    layer.pending_counts = None
                grads = torch.autograd.grad(loss, [p for _, _, p in params], allow_unused=True)
            finally:
                for layer, counts in pending.items():
                    layer.pending_counts = counts
            for (name, i, _), grad in zip(params, grads):
                if grad is not None:
                    energy[key][name][i] += grad.float().square().sum()
    if not domains:
        raise ValueError("Empty diagnostic corpus")
    reports = {domain: {name: stats.report() for name, stats in group.items()}
               for domain, group in domains.items()}
    for name in layers:
        counts = torch.tensor([report[name]["counts"] for report in reports.values()], dtype=torch.float64)
        overall = counts.sum(0) / counts.sum()
        for report, row in zip(reports.values(), counts):
            share = row / row.sum()
            # Lift above one indicates preferential routing relative to the whole corpus.
            report[name]["domain_lift"] = [
                float(s / base) if base else None for s, base in zip(share, overall)
            ]
    for key, group in energy.items():
        for name, squares in group.items():
            reports[key][name]["gradient_l2"] = squares.sqrt().tolist()
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gradients", action="store_true")
    args = p.parse_args()
    model, tok, meta = build_model(args.source_dir, args.source_step, torch.device(args.device), "eval")
    with args.data.open() as f:
        result = diagnose(model, tok, (json.loads(line) for line in f if line.strip()), gradients=args.gradients)
    print(json.dumps(dict(checkpoint=meta["checkpoint_id"], domains=result), allow_nan=False))


if __name__ == "__main__":
    main()
