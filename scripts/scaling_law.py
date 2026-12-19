"""Plan or execute independent base training trials from a JSON experiment."""

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path


def plan(spec, ablation=False):
    common = dict(spec["base"])
    common.setdefault("model-seed", 42)
    common.setdefault("data-shuffle-seed", 42)
    if ablation:
        variants = spec["variants"]
        if not variants or "baseline" in variants:
            raise ValueError("Supply named changes, baseline is automatic")
        trials = {"baseline": {}, **variants}
    else:
        depths, steps = spec["depths"], spec["steps"]
        if any(
            not values or len(set(values)) != len(values) or any(type(x) is not int or x < 1 for x in values)
            for values in (depths, steps)
        ):
            raise ValueError("Use unique positive depths and steps")
        trials = {
            f"d{d}-s{s}": {"depth": d, "num-iterations": s} for d, s in itertools.product(depths, steps)
        }
    for name, changes in trials.items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid trial name")
        if name != "baseline" and ablation and not any(common.get(k) != v for k, v in changes.items()):
            raise ValueError("Ablation must change the baseline")
        if ablation and changes.keys() & {
            "num-iterations",
            "total-batch-size",
            "model-seed",
            "data-shuffle-seed",
            "dataset-path",
        }:
            raise ValueError("Hold budget, seed and dataset fixed across ablations")
        options = {**common, **changes}
        if options.keys() & {"model-tag", "resume-from-step", "target-flops", "target-param-data-ratio"}:
            raise ValueError("Experiments manage tag and schedule")
        for key in ("total-batch-size", "num-iterations", "eval-every"):
            value = options.get(key, 250 if key == "eval-every" else None)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Set a positive {key}")
        flags = []
        for key, value in options.items():
            if not re.fullmatch("[a-z][a-z0-9-]*", key) or type(value) not in (bool, str, int, float):
                raise ValueError(f"Invalid flag {key}")
            if value is not False:
                flags.append("--" + key if value is True else f"--{key}={value}")
        yield name, flags


def summarize(rows, ablation):
    if ablation:
        base = rows["baseline"]
        if any(r["tokens"] != base["tokens"] for r in rows.values()):
            raise ValueError("Unequal token budgets")
        return {"delta_bpb": {k: r["bpb"] - base["bpb"] for k, r in rows.items()}}
    import numpy as np

    data = np.array([[r["params"], r["tokens"], r["bpb"]] for r in rows.values()], dtype=float)
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError("Expected positive finite measurements")
    x = np.column_stack([np.ones(len(data)), np.log(data[:, :2])])
    y = np.log(data[:, 2])
    coeff, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < 3:
        return {"fit": None, "reason": "Need independent parameter and token variation"}
    return {
        "log_bpb_fit": dict(zip(("intercept", "log_params", "log_tokens"), coeff.tolist())),
        "log_rmse": float(np.sqrt(np.mean((x @ coeff - y) ** 2))),
    }


def main(ablation=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.spec.read_bytes())
    from scripts.training_cli import base_parser

    validator = base_parser()
    validator.allow_abbrev = False
    jobs = {}
    tag = uuid.uuid4().hex[:12]
    for name, flags in plan(config, ablation):
        flags.append(f"--model-tag=trial-{tag}-{name}")
        validator.parse_args(flags)
        jobs[name] = [sys.executable, "-m", "scripts.base_train", *flags]
    if not args.execute:
        print(json.dumps(jobs, indent=2))
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(jobs, indent=2))
    rows = {}
    for name, command in jobs.items():
        result = root / (name + ".result.json")
        subprocess.run(command, check=True, env={**os.environ, "NANOCHAT_TRIAL_RESULT": str(result)})
        rows[name] = json.loads(result.read_bytes())
    (root / "summary.json").write_text(
        json.dumps(dict(trials=rows, **summarize(rows, ablation)), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
