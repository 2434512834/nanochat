"""Compare paired real BASE experiment checkpoints without modifying either run."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def flatten(obj, prefix=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from flatten(value, (*prefix, key))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from flatten(value, (*prefix, i))
    elif torch.is_tensor(obj):
        yield prefix, obj


def difference(actual, reference):
    a, b = dict(flatten(actual)), dict(flatten(reference))
    if not a or a.keys() != b.keys():
        raise ValueError("state structure mismatch")
    delta = norm = peak = 0.
    different = elements = 0
    for key in a:
        x, y = a[key], b[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"state layout mismatch at {key}")
        diff = x.double() - y.double()
        if not torch.isfinite(diff).all():
            raise ArithmeticError(f"nonfinite comparison at {key}")
        delta += diff.square().sum().item()
        norm += y.double().square().sum().item()
        different += diff.count_nonzero().item()
        elements += diff.numel()
        if diff.numel():
            peak = max(peak, diff.abs().max().item())
    return dict(relative_l2=(delta/norm)**.5 if norm else None, max_abs=peak,
                different=different, elements=elements)


def read(path, step):
    model, optimizer = [torch.load(path / name, map_location="cpu", weights_only=True)
                        for name in (f"model_{step:06}.pt", f"optim_{step:06}_rank0.pt")]
    meta = json.loads((path/f"meta_{step:06}.json").read_text())
    if not model["checkpoint_id"] == optimizer["checkpoint_id"] == meta["checkpoint_id"]:
        raise ValueError("inconsistent checkpoint identity")
    identity = dict(tokenizer=model["tokenizer_sha256"], model=model["model_config_sha256"],
                    data=meta["validation_data_fingerprint"],
                    cursor=hashlib.sha256(json.dumps(meta["dataloader"], sort_keys=True).encode()).hexdigest())
    logs = list((path/"run_records").rglob("events.jsonl"))
    rows = sorted((e for log in logs for e in map(json.loads, log.read_text().splitlines())
                   if e["event"] == "update"), key=lambda x: x["step"])
    if [r["step"] for r in rows] != list(range(1, step+1)):
        raise ValueError(f"incomplete or duplicate step history in {path}")
    return model["model_state_dict"], optimizer["optimizer_state_dict"]["state"], identity, rows


def compare(root, reference, candidate, step):
    a, b, x, before = read(root/reference, step)
    c, d, y, after = read(root/candidate, step)
    paired = list(zip(before, after, strict=True))
    return dict(reference=reference, candidate=candidate, steps=step,
                identity_matches={k:v == y[k] for k,v in x.items()},
                target_counts_match=all(r["valid_targets"] == t["valid_targets"] for r,t in paired),
                first_mismatch={k:next((r["step"] for r,t in paired if r[k] != t[k]), None)
                                for k in ("weights_sha256", "grad_sha256")},
                parameters=difference(c, a), optimizer_tensors=difference(d, b))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("reference")
    p.add_argument("candidates", nargs="+")
    p.add_argument("--step", type=int, required=True)
    args = p.parse_args()
    for name in args.candidates:
        result = compare(args.directory/"base_checkpoints", args.reference, name, args.step)
        print(json.dumps(result, allow_nan=False))
