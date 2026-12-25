"""Offline dense-model scaling fit, development gates and next-round sampling."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def scaling(rows, flops):
    # L(N,D) = E + A*N^-alpha + B*D^-beta. Fit positive coefficients in scaled units.
    if (not math.isfinite(flops) or flops <= 0 or len(rows) < 6 or
            any(r["split"] != "dev" for r in rows) or len({r["protocol"] for r in rows}) != 1):
        raise ValueError("Need comparable development runs and positive FLOPs")
    n, d, y = np.array([[r[k] for k in ("params", "tokens", "loss")] for r in rows], dtype=float).T
    if (not np.isfinite(n+d+y).all() or min(n.min(), d.min(), y.min()) <= 0
            or min(len(set(n)), len(set(d))) < 3 or len(set(zip(n, d))) < 6):
        raise ValueError("Need positive finite observations and a varied N x D grid")
    candidates = []
    for a in np.arange(1, 17) / 20:
        for b in np.arange(1, 17) / 20:
            x = np.stack([np.ones_like(n), (n/n.min())**-a, (d/d.min())**-b], 1)
            (e, u, v), _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
            if rank == 3 and e >= 0 and min(u, v) > 0:
                err = float(np.mean((y - x @ [e, u, v])**2))
                candidates.append((err, a, b, e, u*n.min()**a, v*d.min()**b))
    if not candidates:
        raise ValueError("Data do not support a decreasing scaling law")
    err, a, b, e, u, v = min(candidates)
    params = (a*u/(b*v) * (flops/6)**b)**(1/(a+b))
    tokens = flops/(6*params)
    return dict(alpha=a, beta=b, floor=e, A=u, B=v, fit_rmse=math.sqrt(err),
                params=round(params), tokens=round(tokens),
                extrapolated=not (n.min() <= params <= n.max() and d.min() <= tokens <= d.max()))


def select(rows, patience):
    if patience < 1:
        raise ValueError("Expected positive patience")
    best = None
    stale = 0
    previous = -1
    for r in rows:
        if (r["split"] != "dev" or r["protocol"] != rows[0]["protocol"]
                or type(r["step"]) is not int or r["step"] <= previous or not r["checkpoint_id"]
                or not math.isfinite(r["loss"]) or r["loss"] < 0 or type(r["passed"]) is not bool):
            raise ValueError("Invalid or incomparable development reports")
        previous = r["step"]
        if r["passed"] and (best is None or r["loss"] < best["loss"]):
            best, stale = r, 0
        else:
            stale += 1
        if stale >= patience:
            break
    return dict(best=best, stop=stale >= patience, through_step=previous)


def schedule(rows):
    # Preserve at least half of each existing sampling weight after normalization.
    if not rows or len({r["task"] for r in rows}) != len(rows):
        raise ValueError("Expected unique tasks")
    weights = {}
    for row in rows:
        base, score = row["weight"], row["accuracy"]
        if row["split"] != "dev" or not 0 < base <= 1 or not 0 <= score <= 1:
            raise ValueError("Invalid task report")
        weights[row["task"]] = base * (2 - score)
    if "train" not in weights:
        raise ValueError("Missing main train task")
    total = sum(weights.values())
    return [dict(start_step=1, weights={k: v/total for k, v in weights.items()})]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["scaling", "select", "schedule"])
    p.add_argument("data", type=Path)
    p.add_argument("--flops", type=float)
    p.add_argument("--patience", type=int, default=3)
    args = p.parse_args()
    from nanochat.training_routes.admission import parse_training_json
    rows = parse_training_json(args.data.read_bytes())
    if args.mode == "scaling":
        if not args.flops:
            p.error("Need --flops")
        result = scaling(rows, args.flops)
    elif args.mode == "select":
        result = select(rows, args.patience)
    else:
        result = schedule(rows)
    print(json.dumps(result, allow_nan=False))
