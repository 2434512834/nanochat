"""Bind a finite local SFT epoch to the curriculum's immutable plan and promotion."""
from pathlib import Path

from nanochat import local_recipe
from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes.budgets import integer


def _load(path):
    plan = parse_training_row(Path(path).read_bytes())
    if (plan.get("format") != local_recipe.FORMAT or
            plan.get("recipe_sha256") != local_recipe.digest({k: v for k, v in plan.items() if k != "recipe_sha256"})):
        raise ValueError("Expected a frozen local-sft-v1 recipe with a valid digest")
    samples = len(plan["indices"])
    capacity = plan["capacity"]
    stats = plan["distribution"]["source_id"].values()
    targets = sum(row["supervised"] for row in stats)
    if (type(capacity) is not int or capacity < 2 or samples < 1 or samples != plan["spec"]["samples"]
            or any(type(i) is not int or i < 0 for i in plan["indices"])
            or sum(row["samples"] for row in stats) != samples or type(targets) is not int or targets < 1):
        raise ValueError("Invalid local SFT capacity, sample count or effective targets")
    binding = dict(path=str(Path(path).resolve()), sha256=plan["recipe_sha256"], samples=samples,
                   supervised_tokens=targets, capacity=capacity)
    return plan, binding


def bind(stage, path, *, conditional_embedding=False):
    """Replace only the formal dialogue input, preserving all validation controls."""
    _, binding = _load(path)
    args = [a for a in stage["args"] if not a.startswith("--sft-dataset-path=")]
    if integer(stage, "max-seq-len") is None:
        args.append(f"--max-seq-len={binding['capacity'] - 1}")
    if conditional_embedding:
        if integer(stage, "isolate-conversations") is None:
            args.append("--isolate-conversations=1")
        args.append("--conditional-embedding")
    args.append(f"--sft-sampling-recipe={binding['path']}")
    stage.update(steps=-1, local_recipe=binding, args=args)
    validate(stage)


def validate(stage):
    binding = stage["local_recipe"]
    args = stage["args"]
    flags = {a.split("=", 1)[0] for a in args}
    if "--conditional-embedding" in flags:
        if ("--no-conditional-embedding" in flags or args.count("--conditional-embedding") != 1
                or integer(stage, "isolate-conversations") != 1):
            raise ValueError("Conditional SFT requires one explicit flag and isolated conversations")
    paths = [a for a in args if a.split("=", 1)[0] == "--sft-sampling-recipe"]
    if (stage["mode"] != "sft" or type(stage["steps"]) is not int or stage["steps"] != -1
            or flags & {"--sft-dataset-path", "--verifiable-task-dir", "--reasoning-corpus", "--verify-rl-holdout"}
            or integer(stage, "chatcore-every", -1) != -1
            or paths != [f"--sft-sampling-recipe={binding['path']}"]
            or integer(stage, "max-seq-len") != binding["capacity"] - 1):
        raise ValueError("Local SFT requires one finite epoch, matching context and a standalone recipe")
    plan, expected = _load(binding["path"])
    if expected != binding:
        raise ValueError("Frozen local SFT recipe changed")
    return plan


def audit_rows(stage):
    """Stage-data can check raw prompts before the new BASE tokenizer exists."""
    plan = validate(stage)
    splits = []
    for split in ("train", "dev"):
        rows = []
        for source in plan["spec"]["sources"]:
            data = local_recipe._source(source, split)
            limit = source.get(split + "_limit", len(data))
            if type(limit) is not int or not 0 < limit <= len(data):
                raise ValueError(f"Invalid {split} limit for {source['id']}")
            rows.extend(data[i] for i in range(limit))
        splits.append(rows)
    train, dev = splits
    if max(plan["indices"]) >= len(train):
        raise ValueError("Frozen SFT recipe index exceeds available source rows")
    selected = [train[i] for i in plan["indices"]]
    if "--conditional-embedding" in stage["args"]:
        from nanochat.control import control_level_for
        if not any(control_level_for(row) is not None for row in selected):
            raise ValueError("Frozen SFT epoch has no first-user 精简等级 0..3 instructions")
    return selected, dev


def complete(stage, meta, step):
    """A periodic save at the last update can precede epoch exhaustion and final eval."""
    binding = stage["local_recipe"]
    saved = meta["sft_resume"]
    coverage = meta["sft_coverage"]
    samples, targets = coverage["committed_examples"], coverage["effective_targets"]
    enabled = "--conditional-embedding" in stage["args"]
    if meta.get("model_config", {}).get("conditional_embedding", False) is not enabled:
        raise ValueError("Local SFT checkpoint conditional embedding differs from the plan")
    if enabled:
        from nanochat.control import CONTROL_POLICY
        counts = meta.get("sft_exposures", {}).get("control_supervised_tokens", {})
        if (saved["config"].get("control_policy", {}).get("version") != CONTROL_POLICY
                or set(counts) != {"none", "0", "1", "2", "3"}
                or any(type(n) is not int or n < 0 for n in counts.values())
                or sum(counts.values()) != targets
                or (samples == binding["samples"] and counts["none"] == targets)):
            raise ValueError("Local SFT control policy or supervised-token counts disagree")
    if (step <= 0 or saved["step"] != step or not meta.get("sft_final_eval_required")
            or saved["config"]["num_iterations"] != -1
            or saved["config"]["sampling_recipe_sha256"] != binding["sha256"]
            or saved["data_fingerprint"] != binding["sha256"]
            or coverage["rejected_seen"] or samples != saved["committed_examples"]
            or targets != saved["committed_targets"]
            or not 0 < samples <= binding["samples"] or not 0 < targets <= binding["supervised_tokens"]):
        raise ValueError("Inconsistent local SFT checkpoint identity or committed counts")
    if samples < binding["samples"]:
        return False
    if targets != binding["supervised_tokens"]:
        raise ValueError("Local SFT effective targets disagree with the frozen epoch")
    return True
