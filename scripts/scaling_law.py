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
    if "seeds" in spec:
        seeds = spec["seeds"]
        if not ablation or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Expected unique unsigned ablation seeds")
        rest = {k:v for k,v in spec.items() if k != "seeds"}
        for seed in seeds:
            base = {**common, "model-seed": seed, "data-shuffle-seed": seed}
            for name, flags in plan(dict(rest, base=base), True):
                yield f"{name}-seed{seed}", flags
        return
    compute = "target_flops" in spec
    if compute and (ablation or "steps" in spec or "num-iterations" in common or "target-flops" in common):
        raise ValueError("Choose one scaling budget")
    common.setdefault("model-seed", 42)
    common.setdefault("data-shuffle-seed", 42)
    if ablation:
        variants = spec["variants"]
        if not variants or "baseline" in variants:
            raise ValueError("Supply named changes, baseline is automatic")
        trials = {"baseline": {}, **variants}
    else:
        depths, steps = spec["depths"], spec["target_flops" if compute else "steps"]
        if any(
            not values or len(set(values)) != len(values) or any(type(x) is not int or x < 1 for x in values)
            for values in (depths, steps)
        ):
            raise ValueError("Use unique positive depths and steps")
        trials = {
            f"d{d}-{'f' if compute else 's'}{s}": {"depth": d, ("target-flops" if compute else "num-iterations"): s} for d, s in itertools.product(depths, steps)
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
        if options.keys() & {"model-tag", "resume-from-step", "target-param-data-ratio"}:
            raise ValueError("Experiments manage tag and schedule")
        if not compute and "target-flops" in options:
            raise ValueError("Experiments manage target-flops")
        for key in ("total-batch-size", "target-flops" if compute else "num-iterations", "eval-every"):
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
        if "baseline" not in rows:
            from statistics import mean, stdev
            groups = {}
            for name, row in rows.items():
                variant, seed = name.rsplit("-seed", 1)
                groups.setdefault(seed, {})[variant] = row
            paired = {s: summarize(g, True)["delta_bpb"] for s,g in groups.items()}
            variants = set().union(*paired.values())
            if any(set(d) != variants for d in paired.values()):
                raise ValueError("Incomplete seed pairs")
            stats = {}
            for v in sorted(variants):
                values = [d[v] for d in paired.values()]
                stats[v] = dict(mean=mean(values), stdev=stdev(values) if len(values)>1 else None)
            return dict(paired_delta_bpb=paired, delta_bpb_stats=stats)
        base = rows["baseline"]
        if any(r["tokens"] != base["tokens"] for r in rows.values()):
            raise ValueError("Unequal token budgets")
        return {"delta_bpb": {k: r["bpb"] - base["bpb"] for k, r in rows.items()}}
    import numpy as np

    data = np.array([[r.get("active_matmul_params", r["params"]), r["tokens"], r["bpb"]] for r in rows.values()], dtype=float)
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


def frontier(rows, tolerance):
    """Best measured BPB per target among trials within the declared FLOPs tolerance."""
    if type(tolerance) not in (int,float) or not 0 <= tolerance < 1:
        raise ValueError("Invalid compute tolerance")
    result = {}
    for target in sorted({r["target_flops"] for r in rows.values()}):
        group = {k:r for k,r in rows.items() if r["target_flops"] == target}
        eligible = [k for k,r in group.items() if abs(r["estimated_flops"]/target - 1) <= tolerance]
        best = min(eligible, key=lambda k: group[k]["bpb"]) if len(eligible) >= 2 else None
        result[str(target)] = dict(winner=best, excluded=sorted(set(group)-set(eligible)))
    return result


def analysis(rows, spec, ablation):
    result = summarize(rows, ablation)
    if "target_flops" not in spec:
        return result
    tolerance = spec.get("flops_tolerance", .02)
    result["frontier"] = frontier(rows, tolerance)
    if "forecast_flops" in spec:
        from scripts.training_plan import scaling
        if spec["base"].get("experts") or spec["base"].get("model-type") == "moe":
            raise ValueError("Dense 6ND extrapolation does not model expert routing")
        points = [dict(split="dev", protocol="validation_bpb", loss=row["bpb"],
                       params=row["active_matmul_params"], tokens=row["tokens"]) for row in rows.values()]
        try:
            result["dense_bpb_forecast"] = scaling(points, spec["forecast_flops"])
        except ValueError as error:
            result["forecast_unavailable"] = str(error)
    return result


def main(ablation=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--estimate", action="store_true", help="Preview parameter counts and rounded compute budgets")
    args = parser.parse_args()
    config = json.loads(args.spec.read_bytes())
    from scripts.training_cli import base_parser

    if "forecast_flops" in config and ("target_flops" not in config
            or config["base"].get("experts") or config["base"].get("model-type") == "moe"
            or type(config["forecast_flops"]) is not int or config["forecast_flops"] <= 0):
        parser.error("Positive forecast_flops requires a dense FLOPs grid")
    validator = base_parser()
    validator.allow_abbrev = False
    jobs, estimates = {}, {}
    tag = uuid.uuid4().hex[:12]
    for name, flags in plan(config, ablation):
        flags.append(f"--model-tag=trial-{tag}-{name}")
        parsed = validator.parse_args(flags)
        if args.estimate:
            from scripts.model_scale import estimate
            estimates[name] = estimate(parsed, config.get("vocab_size", 32768))
        jobs[name] = [sys.executable, "-m", "scripts.base_train", *flags]
    if not args.execute:
        print(json.dumps(estimates if args.estimate else jobs, indent=2))
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(jobs, indent=2))
    rows = {}
    for name, command in jobs.items():
        result = root / (name + ".result.json")
        subprocess.run(command, check=True, env={**os.environ, "NANOCHAT_TRIAL_RESULT": str(result)})
        rows[name] = json.loads(result.read_bytes())
        if "target_flops" in config:
            target = int(name.split("-f")[1])
            rows[name].update(target_flops=target, relative_error=rows[name]["estimated_flops"]/target-1)
    (root / "summary.json").write_text(
        json.dumps(dict(trials=rows, **analysis(rows, config, ablation)), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
