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


def _holdout_fit(rows, depth, tolerance):
    if type(depth) is not int or depth < 1 or type(tolerance) not in (int, float) or not 0 < tolerance < 1:
        raise ValueError("Holdout requires a positive depth and relative error tolerance in (0,1)")
    prefix = f"d{depth}-"
    train = {k: row for k, row in rows.items() if not k.startswith(prefix)}
    held = {k: row for k, row in rows.items() if k.startswith(prefix)}
    if len({name.split("-", 1)[0] for name in train}) < 3 or len(held) < 2:
        return train, {"depth": depth, "passed": False, "reason": "need three fit depths and two held-out budgets"}
    fit = summarize(train, False).get("log_bpb_fit")
    if fit is None:
        return train, {"depth": depth, "passed": False, "reason": "fit unavailable"}
    import math

    trials = {}
    for name, row in held.items():
        size = row.get("active_matmul_params", row["params"])
        tokens, bpb = row["tokens"], row["bpb"]
        if any(not math.isfinite(value) or value <= 0 for value in (size, tokens, bpb)):
            raise ValueError("Expected positive finite held-out measurements")
        predicted = math.exp(fit["intercept"] + fit["log_params"] * math.log(size)
                             + fit["log_tokens"] * math.log(tokens))
        trials[name] = dict(predicted_bpb=predicted, observed_bpb=bpb,
                            relative_error=abs(predicted/bpb - 1))
    return train, {"depth": depth, "trials": trials, "max_relative_error": tolerance,
                   "passed": all(item["relative_error"] <= tolerance for item in trials.values())}


def analysis(rows, spec, ablation):
    ranking = None
    if "target_flops" in spec:
        ranking = frontier(rows, spec.get("flops_tolerance", .02))
        excluded = {k for group in ranking.values() for k in group["excluded"]}
        rows = {key:row for key,row in rows.items() if key not in excluded}
    holdout = None
    if "holdout_depth" in spec:
        if ablation:
            raise ValueError("Depth holdout requires a scaling grid")
        rows, holdout = _holdout_fit(rows, spec["holdout_depth"], spec.get("holdout_max_relative_error", .05))
    result = summarize(rows, ablation) if rows else {"fit":None, "reason":"No eligible trials"}
    if ranking is not None:
        result.update(frontier=ranking, fit_trials=sorted(rows))
    if holdout is not None:
        result.update(holdout=holdout, fit_trials=sorted(rows))
    if "forecast_flops" in spec and holdout is not None and not holdout["passed"]:
        result["forecast_unavailable"] = "Depth holdout did not pass"
    elif "forecast_flops" in spec:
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
    parser.add_argument("--workers", type=int, default=1, help="Local torchrun processes per trial")
    parser.add_argument("--chunk-steps", type=int, help="Pause after this many updates of an unfinished trial")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--resume-grid", action="store_true",
                      help="Verify completed trials and resume interrupted checkpoints")
    mode.add_argument("--estimate", action="store_true", help="Preview parameter counts and rounded compute budgets")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected at least one training process")
    if args.chunk_steps is not None and (args.chunk_steps < 1 or not (args.execute or args.resume_grid)):
        parser.error("--chunk-steps requires a positive update count and execution mode")
    config = json.loads(args.spec.read_bytes())
    from scripts.training_cli import base_parser

    if "forecast_flops" in config and ("target_flops" not in config
            or config["base"].get("experts") or config["base"].get("model-type") == "moe"
            or type(config["forecast_flops"]) is not int or config["forecast_flops"] <= 0):
        parser.error("Positive forecast_flops requires a dense FLOPs grid")
    if "holdout_depth" in config and (ablation or config["holdout_depth"] not in config.get("depths", [])
                                      or len(config["depths"]) < 4):
        parser.error("holdout_depth requires a declared depth in a scaling grid with at least four depths")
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
        if (args.workers > 1 and parsed.device_batch_size and
                parsed.total_batch_size % (args.workers * parsed.device_batch_size * parsed.max_seq_len)):
            parser.error(f"{name} requires an integral distributed accumulation schedule")
        prefix = [sys.executable]
        if args.workers > 1:
            prefix.extend(["-m","torch.distributed.run","--standalone",f"--nproc-per-node={args.workers}"])
        jobs[name] = [*prefix, "-m", "scripts.base_train", *flags]
    if not (args.execute or args.resume_grid):
        print(json.dumps(estimates if args.estimate else jobs, indent=2))
        return
    root = args.output.resolve()
    from filelock import FileLock
    root.mkdir(parents=True, exist_ok=args.resume_grid)
    with FileLock(str(root/".grid.lock"), timeout=0):
        execute_grid(root, jobs, config, ablation, args.resume_grid, args.chunk_steps)


def write_record(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def execute_grid(root, jobs, config, ablation, resume, chunk_steps=None):
    from nanochat.common import get_base_dir
    from nanochat.checkpoint_manager import find_last_step, _verify_candidate_checkpoint
    plan_path = root/"plan.json"
    binding = root/"grid.json"
    identity = dict(config=config, ablation=ablation, base_dir=str(Path(get_base_dir()).resolve()))
    if resume:
        if json.loads(binding.read_bytes()) != identity:
            raise ValueError("Grid configuration or checkpoint root changed")
        previous = json.loads(plan_path.read_bytes())
        if set(previous) != set(jobs):
            raise ValueError("Grid trial names changed")
        for name, command in jobs.items():
            saved = previous[name]
            if (saved[:-1] != command[:-1] or not re.fullmatch(
                    r"--model-tag=trial-[0-9a-f]{12}-"+re.escape(name), saved[-1])):
                raise ValueError("Grid command changed")
            command[-1] = saved[-1]
    else:
        plan_path.write_text(json.dumps(jobs, indent=2))
        binding.write_text(json.dumps(identity, indent=2))
    rows = {}
    protocol = None
    for name, command in jobs.items():
        result = root / (name + ".result.json")
        tag = command[-1].split("=",1)[1]
        directory = Path(identity["base_dir"])/"base_checkpoints"/tag
        if not (resume and result.exists()):
            if resume and any(directory.glob("meta_*.json")):
                step = find_last_step(directory, purpose="resume")
                command = [*command, f"--resume-from-step={step}"]
            pending = root/(name+"."+uuid.uuid4().hex+".pending")
            env = {**os.environ, "NANOCHAT_TRIAL_RESULT": str(pending)}
            if "vocab_size" in config:
                env["NANOCHAT_TRIAL_VOCAB"] = str(config["vocab_size"])
            env["NANOCHAT_GRID_CHUNK"] = str(chunk_steps or 0)
            write_record(root/"progress.json", dict(state="running", trial=name, completed=list(rows)))
            try:
                subprocess.run(command, check=True, env=env)
            except subprocess.CalledProcessError as error:
                write_record(root/"progress.json", dict(state="failed", trial=name,
                             completed=list(rows), returncode=error.returncode))
                raise
            if chunk_steps and not pending.exists():
                saved = find_last_step(directory, purpose="resume")
                state = dict(state="paused", trial=name, step=saved, completed=list(rows))
                write_record(root/"progress.json", state)
                print(json.dumps(state))
                return
        else:
            pending = result
        row = json.loads(pending.read_bytes())
        if row["tag"] != tag or Path(row["checkpoint_dir"]).resolve() != directory:
            raise ValueError("Unexpected trial checkpoint path")
        if row["checkpoint_saved"]:
            meta = _verify_candidate_checkpoint(directory, row["steps"], purpose="model")
            current = (meta["tokenizer"]["sha256"], meta["validation_data_fingerprint"],
                       meta["validation_protocol"])
            if protocol is not None and current != protocol:
                raise ValueError("Tokenizer or validation data changed between trials")
            protocol = current
            schedule = meta["training_schedule"]
            if (not meta["optimization_run"]["eligible_for_full_schedule_ranking"]
                    or not meta["optimization_run"]["final_evaluation_complete"]
                    or schedule["num_iterations"] != row["steps"]
                    or row["tokens"] != row["steps"] * schedule["total_batch_size"]
                    or row["bpb"] != meta["val_bpb"]
                    or row.get("checkpoint_id", meta["checkpoint_id"]) != meta["checkpoint_id"]):
                raise ValueError("Trial metrics do not match the completed checkpoint")
            row["checkpoint_id"] = meta["checkpoint_id"]
            if meta["step"] != row["steps"]:
                raise ValueError("Trial step does not match checkpoint")
        else:
            raise ValueError("Cannot reuse an unsaved trial")
        if pending != result:
            write_record(result, row)
            pending.unlink()
        rows[name] = row
        if "target_flops" in config:
            target = int(name.split("-f")[1])
            rows[name].update(target_flops=target, relative_error=rows[name]["estimated_flops"]/target-1)
    write_record(root/"summary.json", dict(trials=rows, **analysis(rows, config, ablation)))
    write_record(root/"progress.json", dict(state="complete", completed=list(rows)))


if __name__ == "__main__":
    main()
