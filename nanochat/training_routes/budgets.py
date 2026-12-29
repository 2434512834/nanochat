"""Compile explicit global work units into existing stage CLI arguments."""


def positive(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"Expected positive integer {field}")
    return value


def integer(stage, key, default=None):
    flags = stage.get("args", [])
    for i in reversed(range(len(flags))):
        flag, sep, value = flags[i].partition("=")
        if flag == "--" + key:
            return int(value if sep else flags[i + 1])
    return default


def _replace(stage, key, value):
    flags = stage["args"]
    option = "--" + key
    indices = [i for i, arg in enumerate(flags) if arg.split("=", 1)[0] == option]
    if len(indices) > 1:
        raise ValueError(f"Ambiguous budget override for {option}")
    if indices:
        i, = indices
        del flags[i:i+(1 if "=" in flags[i] else 2)]
    flags.append(f"{option}={value}")


def _exact_steps(plan, field, units_per_step, error):
    units = plan[field]
    if "updates" in plan or units % units_per_step:
        raise ValueError(error)
    return units // units_per_step


def _token_budget(stage, plan):
    if "global_batch_tokens" in plan:
        _replace(stage, "total-batch-size", plan["global_batch_tokens"])
    if "input_tokens" in plan:
        batch = positive(integer(stage, "total-batch-size"), "global_batch_tokens")
        stage["steps"] = _exact_steps(
            plan, "input_tokens", batch,
            "Exact input_tokens requires whole batches and no updates override",
        )


def _rollout_budget(stage, plan, workers):
    group = positive(integer(stage, "group-size", 4), "group-size")
    accumulation = positive(integer(stage, "accumulation-steps", 1), "accumulation")
    per_step = workers * accumulation * group
    if "initial_trajectories" in plan:
        stage["steps"] = _exact_steps(
            plan, "initial_trajectories", per_step,
            "Exact initial_trajectories requires whole rollout batches and no updates override",
        )
    if "min_active_trajectories" in plan:
        if plan["min_active_trajectories"] > per_step * plan.get("updates", stage["steps"]):
            raise ValueError("Active trajectories cannot exceed the initial rollout budget")
        _replace(stage, "min-active-trajectories", plan["min_active_trajectories"])


def compile_budgets(stages, budgets):
    """Return a new plan. Never round a requested exact token or rollout budget."""
    if not isinstance(budgets, dict) or not budgets:
        raise ValueError("Expected a nonempty map of stage budgets")
    result = []
    matched = set()
    for stage in stages:
        mode = stage["mode"]
        if mode not in budgets:
            result.append(stage)
            continue
        if mode in matched:
            raise ValueError(f"Ambiguous budget for repeated stage {mode}")
        matched.add(mode)
        stage = dict(stage, args=list(stage.get("args", [])))
        plan = budgets[mode]
        if not isinstance(plan, dict) or not plan:
            raise ValueError(f"Invalid budget for {mode}")
        for key, value in plan.items():
            positive(value, key)
        workers = positive(stage.get("processes", 1), "processes")
        allowed = {"updates"}
        if mode in ("base", "sft"):
            allowed.update(("global_batch_tokens", "input_tokens"))
            _token_budget(stage, plan)
        elif mode in ("joint", "agent", "rlvr", "distill", "cold_start", "dpo"):
            allowed.add("accumulation_steps")
            if "accumulation_steps" in plan:
                _replace(stage, "accumulation-steps", plan["accumulation_steps"])
            if mode in ("joint", "agent", "rlvr"):
                allowed.update(("initial_trajectories", "min_active_trajectories"))
                _rollout_budget(stage, plan, workers)
        else:
            raise ValueError(f"Use the stage-specific plan for {mode}")
        if plan.keys() - allowed:
            raise ValueError(f"Unexpected budget fields for {mode}: {sorted(plan.keys() - allowed)}")
        if "updates" in plan:
            stage["steps"] = plan["updates"]
        result.append(stage)
    if matched != budgets.keys():
        raise ValueError(f"Missing stage for budget: {sorted(budgets.keys() - matched)}")
    return result
