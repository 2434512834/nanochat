"""Enumerate bounded architecture ablations. Never publish or select on held-out answers."""

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import torch

from .checkpoint import record
from .config import load, validate
from .data import prepare
from .experiment import require_current_training, run


def candidates(base, kv_heads, gdn_every, rotary):
    m = base.model
    if base.training.stage != "base" or set(m.layers) != {"dense"} or m.position.mode != "native":
        raise ValueError("Grid search requires a native Dense BASE seed")
    rows = {}
    for heads, stride, fraction in product(kv_heads, gdn_every, rotary):
        if type(stride) is not int or stride == 1 or not 0 <= stride <= len(m.layers):
            raise ValueError("Use 0 for dense or an interval of 2..depth")
        layers = tuple("gdn" if stride and i % stride == 0 else "dense" for i in range(len(m.layers)))
        variant = replace(
            m,
            kv_heads=heads,
            layers=layers,
            gdn_chunk=min(128, m.context) if stride else 0,
            position=replace(m.position, fraction=fraction),
        )
        recipe = validate(replace(base, model=variant))
        if recipe in rows.values():
            raise ValueError("Duplicate architecture")
        rows[f"trial-{len(rows):03}"] = recipe
    if not 1 <= len(rows) <= 64:
        raise ValueError("Specify between 1 and 64 distinct configurations")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--kv-heads", type=int, nargs="+", required=True)
    parser.add_argument("--gdn-every", type=int, nargs="+", required=True)
    parser.add_argument("--rotary", type=float, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if bool(args.dataset) != bool(args.device):
        parser.error("Provide both dataset and device to train, or neither to export recipes")
    base = load(args.base)
    if args.dataset is not None:
        require_current_training(base)
    grid = candidates(base, args.kv_heads, args.gdn_every, args.rotary)
    args.out.mkdir(parents=True, exist_ok=False)
    for tag, recipe in grid.items():
        record(args.out / (tag + ".json"), asdict(recipe))
    if args.dataset is None:
        return
    shared = prepare(args.dataset, base)
    results = []
    for tag, recipe in grid.items():
        trial = run(recipe, args.dataset, args.out / tag, torch.device(args.device), data=shared)
        results.append(
            dict(
                name=tag,
                dev_ce=trial["validation"][-1],
                median_tps=trial["median_tps"],
                parameters=trial["parameters"],
                scores=trial["scores"],
                cache=trial["cache"],
                checkpoint=trial["checkpoint"],
            )
        )
    # Only rank by validation CE. No automatic promotion or test-set feedback.
    record(args.out / "comparison.json", sorted(results, key=lambda row: row["dev_ce"]))


if __name__ == "__main__":
    main()
