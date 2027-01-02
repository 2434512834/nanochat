"""Plan or execute independent base training trials from a JSON experiment."""

import argparse
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import uuid
from functools import cache
from pathlib import Path

from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE, TRAINING_FLOPS_ESTIMATES
from nanochat.training_routes.admission import parse_training_row


@cache
def _boolean_switches():
    """Map BASE switches to their explicit inverse, or None for store_true."""
    from scripts.training_cli import base_parser

    switches = {}
    for action in base_parser()._actions:
        if isinstance(action, argparse.BooleanOptionalAction):
            positive, negative = action.option_strings
            switches[positive] = negative
            switches[negative] = positive
        elif action.nargs == 0 and action.const is True and action.default is False:
            switches.update(dict.fromkeys(action.option_strings))
    return switches


def _trial_flags(options):
    for key, value in options.items():
        if not re.fullmatch("[a-z][a-z0-9-]*", key) or type(value) not in (bool, str, int, float):
            raise ValueError(f"Invalid flag {key}")
        if type(value) is not bool:
            yield f"--{key}={value}"
            continue
        flag = "--" + key
        switches = _boolean_switches()
        if flag not in switches:
            raise ValueError(f"{flag} is not a boolean BASE switch")
        inverse = switches[flag]
        if inverse and inverse[2:] in options:
            raise ValueError(f"Conflicting options {flag} and {inverse}")
        if value or inverse:
            yield flag if value else inverse


def plan(spec, ablation=False):
    if not isinstance(spec.get("base"), dict):
        raise ValueError("Experiment base must be an object")
    if type(spec.get("verify_training_data", False)) is not bool:
        raise ValueError("verify_training_data must be a boolean")
    common = dict(spec["base"])
    if "modules" in spec and (not ablation or "variants" in spec or "matched_pairs" in spec):
        raise ValueError("Module experiments are independent ablations without variant overrides")
    if "matched_pairs" in spec:
        pairs = spec["matched_pairs"]
        if not ablation or "seeds" not in spec or not isinstance(pairs, dict) or not pairs:
            raise ValueError("matched_pairs requires a nonempty mapping and explicit ablation seeds")
        variants = {"baseline", *spec["variants"]}
        for label, pair in pairs.items():
            if (not label or not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                    or any(not isinstance(name, str) or name not in variants for name in pair)):
                raise ValueError(f"Expected [candidate, reference] naming distinct trials in {label!r}")
    if "seeds" in spec:
        seeds = spec["seeds"]
        if not ablation or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Expected unique unsigned ablation seeds")
        rest = {k:v for k,v in spec.items() if k not in ("seeds", "matched_pairs")}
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
    if "modules" in spec:
        from scripts.research_modules import components
        trials = components(spec)
    elif ablation:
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
        if name != "baseline" and ablation and "modules" not in spec and not any(common.get(k) != v for k, v in changes.items()):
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
        yield name, list(_trial_flags(options))


def summarize(rows, ablation):
    if ablation:
        if "baseline" not in rows:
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
                stats[v] = _delta_stats(values)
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


def _delta_stats(values):
    return dict(mean=statistics.mean(values), stdev=statistics.stdev(values) if len(values) > 1 else None)


def _shared_compute_formula(rows):
    formulas = {row.get("flops_estimate", LEGACY_FLOPS_ESTIMATE) for row in rows.values()}
    if len(formulas) != 1 or not formulas.issubset(TRAINING_FLOPS_ESTIMATES):
        raise ValueError("Compute comparisons require a common FLOPs estimate")


def _matched_comparisons(rows, spec, *, preview=False):
    """Require equal model and token budgets. Negative paired BPB favors the candidate."""
    if set(rows) != {name for name, _ in plan(spec, ablation=True)}:
        raise ValueError("Expected all declared ablation trials and seeds")
    _shared_compute_formula(rows)
    fields = ("params", "active_matmul_params", "estimated_flops", "steps", "tokens")
    if not preview:
        fields += ("supervised_tokens",)
    for name, row in rows.items():
        if any(type(row.get(key)) is not int or row[key] <= 0 for key in fields):
            raise ValueError(f"Missing or invalid budget for {name}")
        if not preview and (type(row.get("bpb")) not in (int, float) or not 0 <= row["bpb"] < math.inf):
            raise ValueError(f"Invalid validation BPB for {name}")
    comparisons = {}
    for label, (candidate, reference) in spec["matched_pairs"].items():
        deltas = {}
        for seed in spec["seeds"]:
            left = rows[f"{candidate}-seed{seed}"]
            right = rows[f"{reference}-seed{seed}"]
            for key in fields:
                if left[key] != right[key]:
                    raise ValueError(f"{label} seed {seed}: unequal {key}")
            if not preview:
                deltas[str(seed)] = left["bpb"] - right["bpb"]
        if not preview:
            comparisons[label] = dict(candidate=candidate, reference=reference, by_seed=deltas,
                                      **_delta_stats(list(deltas.values())))
    return comparisons


def frontier(rows, tolerance):
    """Best measured BPB per target among trials within the declared FLOPs tolerance."""
    if type(tolerance) not in (int,float) or not 0 <= tolerance < 1:
        raise ValueError("Invalid compute tolerance")
    if rows:
        _shared_compute_formula(rows)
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
    if ablation and "modules" in spec:
        from scripts.research_modules import module_results
        return dict(summarize(rows, True), module_deltas=module_results(rows, spec))
    if ablation and "matched_pairs" in spec:
        matched = _matched_comparisons(rows, spec)
        return dict(summarize(rows, True), matched_delta_bpb=matched)
    result = summarize(rows, ablation) if rows else {"fit":None, "reason":"No eligible trials"}
    if ranking is not None:
        result.update(frontier=ranking, fit_trials=sorted(rows))
    if holdout is not None:
        result.update(holdout=holdout, fit_trials=sorted(rows))
    if "forecast_flops" in spec and holdout is not None and not holdout["passed"]:
        result["forecast_unavailable"] = "Depth holdout did not pass"
    elif "forecast_flops" in spec:
        from scripts.training_plan import scaling
        if spec["base"].get("moe"):
            raise ValueError("Dense 6ND extrapolation does not model expert routing")
        points = [dict(split="dev", protocol="validation_bpb", loss=row["bpb"],
                       params=row["active_matmul_params"], tokens=row["tokens"]) for row in rows.values()]
        try:
            result["dense_bpb_forecast"] = scaling(points, spec["forecast_flops"])
        except ValueError as error:
            result["forecast_unavailable"] = str(error)
    return result


def main(ablation=False, *, argv=None, gpu_family=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    if ablation:
        parser.add_argument("--only", action="append", help="Compare one module against the baseline (repeatable)")
    parser.add_argument("--workers", type=int, default=1, help="Local torchrun processes per trial")
    parser.add_argument("--chunk-steps", type=int, help="Pause after this many updates of an unfinished trial")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--resume-grid", action="store_true",
                      help="Verify completed trials and resume interrupted checkpoints")
    mode.add_argument("--estimate", action="store_true", help="Preview parameter counts and rounded compute budgets")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Expected at least one training process")
    if args.chunk_steps is not None and (args.chunk_steps < 1 or not (args.execute or args.resume_grid)):
        parser.error("--chunk-steps requires a positive update count and execution mode")
    config = parse_training_row(args.spec.read_bytes())
    if ablation and args.only:
        if "modules" not in config:
            parser.error("--only requires a module recipe")
        config["only"] = args.only
    if not isinstance(config.get("base"), dict):
        parser.error("Experiment base must be an object")
    if "modules" in config:
        if not ablation or not isinstance(config.get("seeds"), list) or not config["seeds"]:
            parser.error("A module recipe requires a nonempty list of ablation seeds")
        if "vocab_size" in config and (type(config["vocab_size"]) is not int or config["vocab_size"] < 1):
            parser.error("Expected a positive integer vocab_size")
    from scripts.training_cli import base_parser

    if gpu_family:
        from scripts.launch_text import choose_device
        if args.workers != 1:
            parser.error("The text launcher binds a single GPU")
        requested = config["base"].get("gpu-model", "auto")
        live = args.execute or args.resume_grid
        try:
            gpu = choose_device(gpu_family, requested, live=live)
        except ValueError as error:
            parser.error(str(error))
        if any({"device-type", "gpu-model"} & variant.keys() for variant in config.get("variants", {}).values()):
            parser.error("Ablation variants must share the launcher's GPU")
        if config["base"].get("device-type", "cuda") != "cuda":
            parser.error("The text launcher requires CUDA")
        config["base"].update({"device-type": "cuda", "gpu-model": gpu})

    if "forecast_flops" in config and ("target_flops" not in config
            or config["base"].get("moe")
            or type(config["forecast_flops"]) is not int or config["forecast_flops"] <= 0):
        parser.error("Positive forecast_flops requires a dense FLOPs grid")
    if "holdout_depth" in config and (ablation or config["holdout_depth"] not in config.get("depths", [])
                                      or len(config["depths"]) < 4):
        parser.error("holdout_depth requires a declared depth in a scaling grid with at least four depths")
    validator = base_parser()
    validator.allow_abbrev = False
    jobs, estimates, trial_options, layouts = {}, {}, {}, {}
    tag = uuid.uuid4().hex[:12]
    for name, flags in plan(config, ablation):
        flags.append(f"--model-tag=trial-{tag}-{name}")
        parsed = validator.parse_args(flags)
        trial_options[name] = parsed
        if args.estimate or "matched_pairs" in config or "modules" in config:
            from scripts.model_scale import estimate
            estimates[name] = estimate(parsed, config.get("vocab_size", 32768))
        if "modules" in config:
            from scripts.research_modules import describe, check_distinct
            choice = name.rsplit("-seed", 1)[0]
            if choice not in layouts:
                layouts[choice] = describe(parsed, config.get("vocab_size", 32768))
            estimates[name]["layout"] = layouts[choice]
        if (args.workers > 1 and parsed.device_batch_size and
                parsed.total_batch_size % (args.workers * parsed.device_batch_size * parsed.max_seq_len)):
            parser.error(f"{name} requires an integral distributed accumulation schedule")
        prefix = [sys.executable]
        if args.workers > 1:
            prefix.extend(["-m","torch.distributed.run","--standalone",f"--nproc-per-node={args.workers}"])
        jobs[name] = [*prefix, "-m", "scripts.base_train", *flags]
    if "matched_pairs" in config:
        _matched_comparisons(estimates, config, preview=True)
    if "modules" in config:
        check_distinct(layouts)
    if not (args.execute or args.resume_grid):
        print(json.dumps(estimates if args.estimate else jobs, indent=2))
        return
    root = args.output.resolve()
    from filelock import FileLock
    root.mkdir(parents=True, exist_ok=args.resume_grid)
    with FileLock(str(root/".grid.lock"), timeout=0):
        execute_grid(root, jobs, config, ablation, args.resume_grid, args.chunk_steps,
                     trial_options=trial_options, workers=args.workers)


def write_record(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def _training_data_contract(meta, options, workers):
    """Recover the byte-bound input and packing policy from each training rank."""
    dataloader = meta.get("dataloader")
    states = dataloader.get("states") if isinstance(dataloader, dict) else None
    if not isinstance(states, list) or len(states) != workers:
        raise ValueError("Unexpected number of training ranks in the checkpoint data contract")
    training_data = None
    for rank, state in enumerate(states):
        config = state.get("config") if isinstance(state, dict) else None
        if not isinstance(config, dict):
            raise ValueError(f"Missing training data contract for rank {rank}")
        loader = dict(config)
        signature = loader.get("dataset_signature")
        if (loader.pop("rank", None) != rank or loader.get("world_size") != workers
                or loader.get("split") != "train"
                or loader.pop("shuffle_seed", None) != options.data_shuffle_seed
                or not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature)
                or (training_data is not None and loader != training_data)):
            raise ValueError(f"Inconsistent training data or seed on rank {rank}")
        training_data = loader
    return training_data


def _verify_planned_trial(row, meta, options):
    """Bind any new or reused BASE trial to the resolved model and horizon."""
    from nanochat.model_config import bind_model_config, parse_model_config
    from nanochat.training.compute import TrainingComputePlan, flops_budget_steps
    from scripts.model_scale import preview_model

    schedule = meta["training_schedule"]
    for field in ("model_seed", "data_shuffle_seed"):
        planned = getattr(options, field)
        if planned is None:
            planned = 42
        if type(schedule.get(field)) is not int or schedule[field] != planned:
            raise ValueError(f"Trial {field} differs from the plan")
    if type(meta["model_init_seed"]) is not int or meta["model_init_seed"] != schedule["model_seed"]:
        raise ValueError("Model initialization seed differs from the plan")

    config = parse_model_config(meta, require_digest=True)
    if options.compute_dtype not in (None, "auto", config.compute_dtype):
        raise ValueError("Trial compute dtype differs from the plan")
    precision = meta.get("precision_policy")
    if precision is not None and precision.get("compute_dtype") != config.compute_dtype:
        raise ValueError("Trial precision policy disagrees with the model dtype")
    if getattr(options, "strict_fp32", False) and config.compute_dtype != "float32":
        raise ValueError("Trial compute dtype differs from strict FP32 plan")
    user_config = meta.get("user_config", {})
    planned_data = getattr(options, "dataset_path", None)
    if planned_data is not None:
        def roots(paths):
            if isinstance(paths, (str, Path)):
                paths = [paths]
            if not isinstance(paths, list) or not paths or not all(isinstance(p, (str, Path)) and p for p in paths):
                raise ValueError("Trial dataset paths must be an ordered nonempty list")
            return [Path(path).expanduser().resolve() for path in paths]

        if roots(user_config.get("dataset_path")) != roots(planned_data):
            raise ValueError("Trial dataset path differs from the plan")
    model = preview_model(options, config.vocab_size, config.compute_dtype)
    if bind_model_config(model.config)["model_config_sha256"] != bind_model_config(config)["model_config_sha256"]:
        planned = model.config
        raise ValueError("Trial architecture differs from the plan: "
                         f"planned {planned.n_layer} layers, width {planned.n_embd}, "
                         f"{planned.n_head} Q/{planned.n_kv_head} KV, {planned.attention_variant}; "
                         f"actual {config.n_layer} layers, width {config.n_embd}, "
                         f"{config.n_head} Q/{config.n_kv_head} KV, {config.attention_variant}")
    counts = model.num_scaling_params()
    scaling_params = counts["transformer_matrices"] + counts["lm_head"]
    batch = schedule["total_batch_size"]
    if (type(batch) is not int or batch <= 0
            or options.total_batch_size not in (None, -1, batch)):
        raise ValueError("Trial total_batch_size differs from the plan")
    if "device_batch_size" in meta:
        world = len(meta.get("dataloader", {}).get("states", ()))
        micro = meta["device_batch_size"] * config.sequence_len * world
        if micro <= 0 or batch != micro * schedule["grad_accum_steps"]:
            raise ValueError("Trial batch size disagrees with its accumulation and data ranks")
    formula = getattr(options, "flops_estimate", LEGACY_FLOPS_ESTIMATE)
    if (schedule.get("flops_estimate", LEGACY_FLOPS_ESTIMATE) != formula
            or row.get("flops_estimate", LEGACY_FLOPS_ESTIMATE) != formula):
        raise ValueError("Trial FLOPs estimate differs from the plan")
    compute = TrainingComputePlan(model, batch, getattr(options, "length_warmup", None), formula,
                                  mtp_depth=getattr(options, "mtp_depth", 0))
    steps = options.num_iterations
    if steps <= 0:
        if options.target_flops <= 0:
            steps = int(options.target_param_data_ratio * scaling_params) // batch
        elif "flops_estimate" in schedule:
            steps = compute.budget_steps(options.target_flops)
        else:
            steps = flops_budget_steps(options.target_flops, model.estimate_flops(), batch)
    if schedule["num_iterations"] != steps or row["tokens"] != steps * batch:
        raise ValueError("Trial num_iterations differs from the planned budget")
    expected = dict(params=counts["total"], scaling_params=scaling_params,
                    active_matmul_params=model.num_matmul_params(), estimated_flops=compute.total_cost(steps))
    if schedule.get("planned_flops", expected["estimated_flops"]) != expected["estimated_flops"]:
        raise ValueError("Trial planned FLOPs differ from the bound model")
    for key, value in expected.items():
        if type(row.get(key)) is not int or row[key] != value:
            raise ValueError(f"Trial {key} differs from the bound model")
    return config


def _verify_matched_trial(row, meta, options, workers, *, model_config=None):
    """Also verify the controls which must be shared by matched comparisons."""
    config = model_config if model_config is not None else _verify_planned_trial(row, meta, options)
    training_data = _training_data_contract(meta, options, workers)
    supervised = meta["loop_state"]["cumulative_data_metrics"]["supervised_tokens"]
    if type(supervised) is not int or not 0 < supervised <= row["tokens"]:
        raise ValueError("Invalid supervised token count")
    validation = meta["validation_details"]
    if (not re.fullmatch("[0-9a-f]{64}", meta["validation_data_fingerprint"])
            or not meta["validation_protocol"] or validation["bpb"] != row["bpb"]
            or validation["scored_bytes"] <= 0 or meta["user_config"]["eval_tokens"] != options.eval_tokens):
        raise ValueError("Inconsistent validation data or BPB")
    bindings = dict(supervised_tokens=supervised, train_dataset_signature=training_data["dataset_signature"],
                    validation_data_fingerprint=meta["validation_data_fingerprint"],
                    validation_scored_bytes=validation["scored_bytes"], model_config_sha256=meta["model_config_sha256"],
                    tokenizer_sha256=meta["tokenizer"]["sha256"])
    for key, value in bindings.items():
        if key in row and row[key] != value:
            raise ValueError(f"Saved trial {key} differs from checkpoint")
    row.update(bindings)
    policy = meta["training_policy"]
    return (training_data, config.compute_dtype, policy["attention_backend"], policy["reset_document_positions"],
            options.eval_tokens, validation["scored_bytes"], validation["unique_documents"], validation["max_batches"])


def execute_grid(root, jobs, config, ablation, resume, chunk_steps=None, *, trial_options=None, workers=1):
    from nanochat.common import get_base_dir
    from nanochat.checkpoint_manager import find_last_step, _verify_candidate_checkpoint
    plan_path = root/"plan.json"
    binding = root/"grid.json"
    identity = dict(config=config, ablation=ablation, base_dir=str(Path(get_base_dir()).resolve()))
    if resume:
        if parse_training_row(binding.read_bytes()) != identity:
            raise ValueError("Grid configuration or checkpoint root changed")
        previous = parse_training_row(plan_path.read_bytes())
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
    verify_data = config.get("verify_training_data", False)
    training_contract = None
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
        row = parse_training_row(pending.read_bytes())
        if row["tag"] != tag or Path(row["checkpoint_dir"]).resolve() != directory:
            raise ValueError("Unexpected trial checkpoint path")
        if row["checkpoint_saved"]:
            meta = _verify_candidate_checkpoint(directory, row["steps"], purpose="model")
            current = (meta["tokenizer"]["sha256"], meta["validation_data_fingerprint"],
                       meta["validation_protocol"])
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
            try:
                model_config = _verify_planned_trial(row, meta, trial_options[name])
                if "vocab_size" in config and model_config.vocab_size != config["vocab_size"]:
                    raise ValueError("Trial vocabulary size differs from the plan")
            except (ValueError, KeyError) as error:
                write_record(root/"progress.json", dict(state="failed", trial=name,
                             completed=list(rows), error=str(error)))
                raise
            if "matched_pairs" in config or "modules" in config:
                current += _verify_matched_trial(row, meta, trial_options[name], workers, model_config=model_config)
            elif verify_data:
                loader = _training_data_contract(meta, trial_options[name], workers)
                if training_contract is not None and loader != training_contract:
                    raise ValueError(f"Training data or packing changed between trials at {name}")
                training_contract = loader
                signature = loader["dataset_signature"]
                if row.get("train_dataset_signature", signature) != signature:
                    raise ValueError("Saved trial train_dataset_signature differs from checkpoint")
                row["train_dataset_signature"] = signature
            if "modules" in config:
                from scripts.research_modules import verify_module_schedule
                current += (verify_module_schedule(row, meta, trial_options[name]),)
            if protocol is not None and current != protocol:
                raise ValueError("Tokenizer, data, evaluation protocol, or effective matrix decay changed between trials")
            protocol = current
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
