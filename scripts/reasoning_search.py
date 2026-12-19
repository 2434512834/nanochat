"""Run budgeted inference or blind evaluation on a local checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path

from nanochat.reasoning.scaling import Policy, decoder, search
from nanochat.reasoning.tasks import accepted, read_tasks


def generate_batch(source, rows, policy, device, *, explore=False, seed=42):
    import torch
    from nanochat.checkpoint_manager import build_model

    model, tok, meta = build_model(Path(source["dir"]), source["step"], torch.device(device), "eval")
    if source.get("checkpoint_id", meta["checkpoint_id"]) != meta["checkpoint_id"]:
        raise ValueError("Checkpoint changed")
    draw = decoder(model, tok)
    return [search(row["prompt"], draw, policy, difficulty=row.get("difficulty"),
                   explore=explore, seed=seed + i*(policy.candidates + policy.refinements))
            for i, row in enumerate(rows)]


def evaluate(rows, predictions):
    bins = [[0, 0., 0] for _ in range(10)]
    squared = 0.
    correct = Counter()
    totals = Counter()
    for row, result in zip(rows, predictions, strict=True):
        domain = row.get("domain", "general")
        totals[domain] += 1
        hit = int(accepted(row, result["answer"]))
        correct[domain] += hit
        if result["attempts"] >= 2 and "agreement" in result:
            confidence = result["agreement"]
            bucket = bins[min(9, int(10 * confidence))]
            bucket[0] += 1
            bucket[1] += confidence
            bucket[2] += hit
            squared += (hit - confidence)**2
    count = sum(b[0] for b in bins)
    calibration = dict(count=count, brier=squared/count if count else None,
                       ece=sum(abs(s-h) for _,s,h in bins)/count if count else None,
                       bins=bins)
    return dict(calibration=calibration, accuracy=sum(correct.values())/len(rows), count=len(rows),
                domains={d:correct[d]/n for d,n in totals.items()},
                tokens=sum(p["tokens"] for p in predictions),
                attempts=sum(p["attempts"] for p in predictions))


def calibrate(reference, predictions):
    """Smoothed empirical accuracy by vote bin on a separate calibration split."""
    bins = reference["calibration"]["bins"]
    if not reference["calibration"]["count"]:
        raise ValueError("Calibration requires multi-attempt predictions")
    adjusted = []
    for result in predictions:
        if result["attempts"] < 2:
            adjusted.append(result)
            continue
        n, _, hits = bins[min(9, int(10 * result["agreement"]))]
        adjusted.append(dict(result, agreement=(hits + 1) / (n + 2) if n else result["agreement"]))
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--source-step", required=True, type=int)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--difficulty", type=float)
    parser.add_argument("--calibration", type=Path, help="Separate calibration split for --dev")
    for key, default in vars(Policy()).items():
        parser.add_argument("--"+key.replace("_", "-"), type=int, default=default)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--dev", type=Path)
    args = parser.parse_args()
    policy = Policy(**{k:getattr(args,k) for k in vars(Policy())})
    rows = read_tasks(args.dev, "dev") if args.dev else [dict(prompt=args.prompt, difficulty=args.difficulty)]
    source = dict(dir=args.source_dir, step=args.source_step)
    if args.calibration:
        if not args.dev:
            parser.error("--calibration requires --dev")
        from nanochat.reasoning.tasks import isolated
        calibration = read_tasks(args.calibration, "calibration")
        isolated(calibration, rows)
        reference = evaluate(calibration, generate_batch(source, calibration, policy, args.device))
    results = generate_batch(source, rows, policy, args.device)
    report = evaluate(rows, results) if args.dev else results[0]
    if args.calibration:
        report["adjusted"] = evaluate(rows, calibrate(reference, results))["calibration"]
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
