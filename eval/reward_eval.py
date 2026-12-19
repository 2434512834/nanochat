"""Evaluate a frozen readout on independent labeled prompts or rank unlabeled documents."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.admission import prompt_key
from scripts.daily_zh import dump
from scripts.post_train import read_rows
from scripts.reward_train import load_head, features


def metrics(logits, labels):
    if not torch.isfinite(logits).all() or logits.shape != labels.shape or not logits.numel():
        raise ValueError("Invalid reward predictions")
    prob = logits.sigmoid()
    ece = 0.
    bins = (prob * 10).long().clamp(max=9)
    for i in range(10):
        mask = bins == i
        if mask.any():
            ece += (prob[mask] - labels[mask]).sum().abs().item() / len(prob)
    return dict(n=len(prob), loss=F.binary_cross_entropy_with_logits(logits, labels).item(),
                accuracy=(((2*labels-1)*logits).sign().mean().item()+1)/2,
                brier=(prob-labels).square().mean().item(), ece=ece)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--rank-output", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    model, tok, meta = build_model(args.source_dir, args.source_step, torch.device(args.device), "eval")
    head, sha, w = load_head(args.head, meta["checkpoint_id"], "cpu", ("quality", "process", "pair", "outcome"))
    kind = head["kind"]
    rows = read_rows(args.data, {})
    if args.rank_output:
        if kind != "quality":
            p.error("Ranking needs a quality head")
        x, _ = features(model, tok, [dict(r, label=0) for r in rows], kind)
        scores = (x @ w + head["bias"]).sigmoid().tolist()
        if not torch.isfinite(torch.tensor(scores)).all():
            raise ValueError("Invalid quality scores")
        dump(args.rank_output, (dict(r, quality_score=s, head_sha256=sha)
                                for s, r in sorted(zip(scores, rows), key=lambda pair: -pair[0])))
    else:
        known = set(head["prompts"])
        if any(prompt_key(r["text" if kind == "quality" else "prompt"]).hex() in known for r in rows):
            raise ValueError("Reward evaluation overlaps training or validation")
        x, y = features(model, tok, rows, kind)
        logits = x @ w + head["bias"]
        if kind == "pair":
            # Include both orderings so the first response is not always labeled positive.
            logits, y = torch.cat([logits, -logits]), torch.cat([y, 1-y])
        print(json.dumps(dict(**metrics(logits, y), rows=len(rows), kind=kind, head_sha256=sha)))


if __name__ == "__main__":
    main()
