"""Report per-domain expert use for an existing checkpoint on JSONL text."""
import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.experts import SparseExperts


class RoutingStats:
    def __init__(self, k):
        self.k = k
        self.counts = None
        self.confidence = self.entropy = 0.

    @torch.no_grad()
    def __call__(self, module, inputs, logits):
        probs = logits.float().softmax(-1)
        values, ids = probs.topk(self.k)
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
def diagnose(model, tokenizer, rows):
    layers = {name: m for name, m in model.named_modules() if isinstance(m, SparseExperts)}
    if not layers:
        raise ValueError("Expected a MoE checkpoint")
    domains = {}
    for row in rows:
        ids = tokenizer.encode(row["text"])[:model.config.sequence_len]
        if not ids:
            raise ValueError("Empty diagnostic document")
        key = row.get("domain", "all")
        if key not in domains:
            domains[key] = {name: RoutingStats(m.k) for name, m in layers.items()}
        handles = [m.router.register_forward_hook(domains[key][name]) for name, m in layers.items()]
        try:
            model(torch.tensor([ids], device=model.get_device()), logits_mode="hidden")
        finally:
            for handle in handles:
                handle.remove()
    if not domains:
        raise ValueError("Empty diagnostic corpus")
    return {domain: {name: stats.report() for name, stats in layers.items()}
            for domain, layers in domains.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    model, tok, meta = build_model(args.source_dir, args.source_step, torch.device(args.device), "eval")
    with args.data.open() as f:
        result = diagnose(model, tok, (json.loads(line) for line in f if line.strip()))
    print(json.dumps(dict(checkpoint=meta["checkpoint_id"], domains=result), allow_nan=False))


if __name__ == "__main__":
    main()
