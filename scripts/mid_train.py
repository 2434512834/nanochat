"""Compile a seven-stage CPT plan and retain the last accepted checkpoint."""
import argparse
from pathlib import Path

from filelock import FileLock
from nanochat.training_routes.admission import parse_training_row
from scripts.training_cycle import publish
from scripts.stage_pipeline import run_pipeline

ORDER = ("knowledge", "math", "code", "logic", "instructions", "long", "fusion")


def apply_budget(spec, budgets):
    """Resolve global supervision floors using measured targets per sampled window."""
    if not isinstance(budgets, dict) or set(budgets) != set(ORDER):
        raise ValueError("Supply a budget for each of the seven MID stages")
    workers = spec.get("processes", 1)
    managed = {"--accumulation-steps", "--min-supervised-tokens", "--max-seq-len"}
    if any(arg.split("=", 1)[0] in managed for arg in spec.get("runtime_args", [])):
        raise ValueError("MID budget conflicts with runtime overrides")
    stages = []
    for stage in spec["stages"]:
        plan = budgets[stage["name"]]
        if not isinstance(plan, dict) or set(plan) != {"target", "targets_per_window", "global_windows"}:
            raise ValueError("Expected target, targets_per_window and global_windows")
        target, estimate, windows = (plan[k] for k in ("target", "targets_per_window", "global_windows"))
        if any(type(x) is not int or x <= 0 for x in (target, estimate, windows, workers)):
            raise ValueError("Budget inputs must be positive integers")
        if estimate > stage["context"] or windows % workers:
            raise ValueError("Check context length and divisibility of global windows across workers")
        batch = estimate * windows
        stages.append(dict(stage, steps=(target + batch - 1) // batch))
    return dict(spec, stages=stages, supervision_budget=budgets)


def compile_plan(spec, root):
    if "supervision_budget" in spec:
        spec = apply_budget(spec, spec["supervision_budget"])
    if [s["name"] for s in spec["stages"]] != list(ORDER):
        raise ValueError(f"Expected stages in order {ORDER}")
    root.mkdir(parents=True, exist_ok=True)
    stages = []
    for stage in spec["stages"]:
        name = stage["name"]
        args = ["--train", stage["train"], "--validation", stage["validation"],
                "--lr", str(stage["lr"]), "--max-seq-len", str(stage["context"]),
                "--replay", spec["replay"], "--replay-validation", spec["replay_validation"]]
        tasks = stage.get("tasks", {})
        if "supervision_budget" in spec:
            plan = spec["supervision_budget"][name]
            args.extend(["--accumulation-steps", str(plan["global_windows"] // spec.get("processes", 1)),
                         "--min-supervised-tokens", str(plan["target"]), "--audit-domain-supervision"])
        for key, path in tasks.items():
            args.extend(["--task", key, path])
        weights = stage["weights"]
        if set(weights) != {"train", "replay", *tasks} or any(w <= 0 for w in weights.values()):
            raise ValueError("Every task and replay needs positive sampling weight")
        schedule = root / (name + "-schedule.json")
        publish(schedule, [dict(start_step=1, weights=weights)])
        args.extend(["--sampling-schedule", str(schedule)])
        objective = stage["objective"]
        if objective == "fim":
            args.extend(["--fim-rate", str(stage.get("fim_rate", .5))])
        elif objective == "kd":
            args.extend(["--teacher-dir", stage["teacher"]["dir"], "--teacher-step",
                         str(stage["teacher"]["step"]), "--soft-weight", str(stage.get("soft_weight", .5))])
        elif objective != "ce":
            raise ValueError("Choose ce, fim or kd")
        if stage.get("extend"):
            args.extend(["--extend-context-to", str(stage["context"])])
        gates = [dict(split=split, metric="loss", op="max_increase", value=limit)
                 for split, limit in [("validation", stage.get("max_increase", 0)),
                                      ("replay_validation", spec["max_replay_increase"])]]
        stages.append(dict(name=name, mode="cpt", output_dir=str(root/name), steps=stage["steps"],
                           args=args + spec.get("runtime_args", []), gates=gates,
                           processes=spec.get("processes", 1)))
    return dict(version=1, profile="formal", source=spec["source"], stages=stages,
                **{key:spec[key] for key in ("dev_gate", "capabilities", "continual_config") if key in spec})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    spec = parse_training_row(args.spec.read_bytes())
    root = Path(spec["run_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root/".mid.lock"), timeout=0):
        plan = root/"plan.json"
        if plan.exists() and parse_training_row(plan.read_bytes()) != spec:
            raise ValueError("Use a fresh run directory for a changed plan")
        publish(plan, spec)
        path = root/"pipeline.json"
        publish(path, compile_plan(spec, root))
        print(path)
        if args.execute:
            from nanochat.checkpoint_manager import _verify_candidate_checkpoint
            source = spec["source"]
            uid = _verify_candidate_checkpoint(Path(source["dir"]), source["step"], purpose="model")["checkpoint_id"]
            pointer = root/"promoted.json"
            if not pointer.exists():
                publish(pointer, dict(source, checkpoint_id=uid))
            run_pipeline(path, on_promotion=lambda record: publish(pointer, record))


if __name__ == "__main__":
    main()
