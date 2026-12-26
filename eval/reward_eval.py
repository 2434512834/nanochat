"""Evaluate a frozen readout on independent labeled prompts or rank unlabeled documents."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.admission import questions
from scripts.daily_zh import dump
from scripts.post_train import read_rows
from scripts.reward_train import features, load_head


def _auc(logits, labels):
    """Fraction of positive/negative pairs ranked correctly, half credit for ties."""
    positives = labels.sum().item()
    negatives = labels.numel() - positives
    if not positives or not negatives:
        return None
    ordered, indices = logits.sort()
    _, counts = ordered.unique_consecutive(return_counts=True)
    ends = counts.cumsum(0)
    ranks = ends - (counts - 1).double() / 2
    rank_sum = (labels[indices] * ranks.repeat_interleave(counts)).sum().item()
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def metrics(logits, labels):
    if (logits.ndim != 1 or not logits.is_floating_point() or not logits.numel()
            or logits.shape != labels.shape or not torch.isfinite(logits).all()
            or not ((labels == 0) | (labels == 1)).all()):
        raise ValueError("Invalid reward predictions")
    # Validation runs on a CPU readout. Accumulate in FP64 even for FP32 heads.
    logits, labels = logits.double(), labels.double()
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite reward loss")
    prob = logits.sigmoid()
    ece = 0.
    bins = (prob * 10).long().clamp(max=9)
    for i in range(10):
        mask = bins == i
        if mask.any():
            ece += (prob[mask] - labels[mask]).sum().abs().item() / len(prob)
    return {"n": len(prob), "loss": loss.item(), "roc_auc": _auc(logits, labels),
            "accuracy": (((2*labels-1)*logits).sign().mean().item()+1)/2,
            "brier": (prob-labels).square().mean().item(), "ece": ece}


def _rank_documents(path, rows, logits, sha):
    if logits.shape != (len(rows),) or not torch.isfinite(logits).all():
        raise ValueError("Invalid quality scores")
    # Sigmoid can round distinct logits to the same probability. Preserve
    # input order only for actual ties, keeping the published score in [0, 1].
    order = logits.argsort(descending=True, stable=True).tolist()
    scores = logits.sigmoid().tolist()
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "ranked.jsonl"
        dump(staged, (dict(rows[i], quality_score=scores[i], head_sha256=sha) for i in order))
        os.link(staged, path)  # Atomic publication without replacing an existing result.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--rank-output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--feature-batch-size", type=int, default=1)
    args = p.parse_args()
    model, tok, meta = build_model(args.source_dir, args.source_step, torch.device(args.device), "eval")
    head, sha, w = load_head(args.head, meta["checkpoint_id"], "cpu", ("quality", "process", "pair", "outcome"))
    kind = head["kind"]
    rows = read_rows(args.data, {})
    if args.rank_output:
        if kind != "quality":
            p.error("Ranking needs a quality head")
        x, _ = features(model, tok, [dict(r, label=0) for r in rows], kind, batch_size=args.feature_batch_size)
        _rank_documents(args.rank_output, rows, x @ w + head["bias"], sha)
    else:
        known = set(head["prompts"])
        if any(key.hex() in known for r in rows
               for key in questions(r["text" if kind == "quality" else "prompt"])):
            raise ValueError("Reward evaluation overlaps training or validation")
        shared = head.get("share_process_prefixes", False)
        process_stats = {}
        x, y = features(model, tok, rows, kind, batch_size=args.feature_batch_size,
                        share_process_prefixes=shared, process_stats=process_stats)
        logits = x @ w + head["bias"]
        if kind == "pair":
            # Include both orderings so the first response is not always labeled positive.
            logits, y = torch.cat([logits, -logits]), torch.cat([y, 1-y])
        result = dict(**metrics(logits, y), rows=len(rows), kind=kind, head_sha256=sha,
                      feature_batch_size=args.feature_batch_size)
        if shared:
            result.update(share_process_prefixes=True, process_readout=process_stats)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
