"""Stage sampling policies. No RNG independent from the checkpointed sampler."""
import math
import hashlib
import json
from array import array
import torch
from .disk_examples import DiskExamples


def prepare_datasets(datasets, validation, args):
    if args.data_guard != "off":
        def key(example):
            identity = getattr(example, "info", {}).get("identity")
            return hashlib.sha256(json.dumps([identity, example], separators=(",", ":")).encode()).digest()

        held_out = {key(e) for group in validation if group for e in group}
        if getattr(args, "preference", None) and len(held_out) != sum(len(group) for group in validation if group):
            raise ValueError("Duplicate preference pairs cannot count toward validation gates")
        seen = set()
        for name, dataset in datasets.items():
            kept = array("Q")
            for index, example in enumerate(dataset):
                identity = key(example)
                if identity in held_out:
                    raise ValueError(f"Validation leakage in {name}")
                if args.data_guard == "dedup" and identity in seen:
                    continue
                kept.append(index)
                if args.data_guard == "dedup":
                    seen.add(identity)
            if not kept:
                raise ValueError(f"No samples remaining in {name}")
            if len(kept) != len(dataset):
                if isinstance(dataset, DiskExamples):
                    dataset.retain(kept)
                else:
                    dataset[:] = [dataset[i] for i in kept]
    if args.sampler == "length":
        for dataset in datasets.values():
            dataset.sort(key=lambda e: max(len(x) for x, _ in e))


def draw(dataset, rng, args, update, objective):
    if args.sampler == "uniform":
        return rng.choice(dataset)
    if args.sampler == "length":
        progress = 1 if args.steps == 1 else (update - 1) / (args.steps - 1)
        fraction = args.initial_fraction + (1 - args.initial_fraction) * progress
        return dataset[rng.randrange(min(len(dataset), math.ceil(len(dataset) * fraction)))]
    if args.sampler == "hard":
        candidates = rng.sample(dataset, min(args.hard_candidates, len(dataset)))
        with torch.no_grad():
            return max(candidates, key=lambda e: objective(e)[0].item())
    raise ValueError(args.sampler)
