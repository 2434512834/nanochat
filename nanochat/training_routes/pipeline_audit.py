"""Cross-stage restrictions for a formal manifest, evaluated before any update."""
import argparse
import hashlib
from pathlib import Path

from .admission import SplitGuard, parse_training_row


def imported_reward(stage):
    """Read the exact inventory of a pre-fitted head, including selection data."""
    args = stage.get("args", [])
    flags = [a for a in args if a.split("=", 1)[0] == "--online-reward"]
    if not flags:
        return None
    if len(flags) != 1:
        raise ValueError("Ambiguous online reward head")
    import io
    import torch
    from eval.strict import hashes
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--online-reward", type=Path, required=True)
    raw = parser.parse_known_args(args)[0].online_reward.read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    return hashlib.sha256(raw).hexdigest(), hashes(state.get("prompts"))


def reward_sources(stages):
    """Expose automatic reward fitting and model selection to the same split guard.

    Only the prompt is used for isolation, as in reward_train. No preference
    pairs are synthesized or consumed by this audit.
    """
    for index, stage in enumerate(stages):
        if "reward" not in stage:
            continue
        args = stage["reward"]["args"]
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError("Expected reward arguments")
        flags = [a.split("=", 1)[0] for a in args]
        if (any(flags.count(key) != 1 for key in ("--kind", "--train", "--validation"))
                or set(flags) & {"--output", "--source-dir", "--source-step"}):
            raise ValueError("Automatic reward training needs unique kind, train and validation options")
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--kind", choices=("process", "outcome"), required=True)
        parser.add_argument("--train", required=True)
        parser.add_argument("--validation", required=True)
        opts, _ = parser.parse_known_args(args)
        yield dict(name=f"reward-{index}", mode="dpo", kind=opts.kind,
                   args=["--train", opts.train, "--validation", opts.validation])


def stage_sources(stage):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--task", nargs=2, action="append", default=[])
    if stage["mode"] == "cpt":
        parser.add_argument("--replay")
        parser.add_argument("--replay-validation")
    args, _ = parser.parse_known_args(stage["args"])
    yield "train", args.train, False
    yield "validation", args.validation, True
    for name, path in args.task:
        yield name, path, False
    if getattr(args, "replay", None):
        yield "replay", args.replay, False
    if getattr(args, "replay_validation", None):
        yield "replay_validation", args.replay_validation, True


def audit_stage_splits(stages, dev_cases=(), *, continual_paths=(), reward_prompts=(), sft_rows=None):
    sources = [(stage, *item) for stage in stages for item in stage_sources(stage)]
    check_rewards = any(stage.get("kind") in ("outcome", "process") for stage, *_ in sources)
    held_out = set()
    guard = SplitGuard("dpo", held_out=held_out, reward=check_rewards)
    for case in dev_cases:
        guard.check({"prompt": case["messages"], "group_id": case.get("family_id"),
                     "sample_id": case.get("sample_id"), "parent_id": case.get("parent_id"),
                     "semantic_cluster": case.get("semantic_cluster")}, True)
    dev_keys = held_out.copy()
    bindings = {}
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--continual-config")
    plans = set(continual_paths)
    for stage in stages:
        cfg = parser.parse_known_args(stage["args"])[0].continual_config
        if cfg:
            plans.add(cfg)
    for validation in (True, False):
        if sft_rows is not None:
            # Every user turn can condition a supervised answer. Never
            # admit a training turn shared with any native or local held-out set.
            local = SplitGuard("distill", held_out=held_out, reward=check_rewards)
            for row in sft_rows[int(validation)]:
                local.check({k: row[k] for k in ("messages", "group_id", "parent_id",
                                                 "sample_id", "semantic_cluster") if k in row}, validation)
        if not validation and any(("prompt", bytes.fromhex(k)) in held_out for k in reward_prompts):
            raise ValueError("Imported reward head overlaps held-out prompts")
        for cfg in plans:
            from .continual import files, register
            for _,split,file in files(cfg):
                if (split == "validation") == validation:
                    for line in file.read_bytes().splitlines():
                        if line.strip():
                            register(held_out, parse_training_row(line), validation)
        for stage, name, path, held in sources:
            if validation != held:
                continue
            path = Path(path).resolve()
            reward = stage.get("kind") in ("outcome", "process")
            guard = SplitGuard(stage["mode"], held_out=held_out, include_documents=True,
                               reward=reward or (validation and check_rewards))
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    digest.update(line)
                    if not line.strip():
                        continue
                    try:
                        row = parse_training_row(line)
                        if held and reward:
                            # Head selection must not use the promotion suite.
                            SplitGuard("dpo", held_out=dev_keys, reward=True).check(row, False)
                        guard.check(row, held)
                    except (KeyError, ValueError, TypeError) as exc:
                        raise ValueError(f"{stage['name']} {path}:{number}: {exc}") from exc
            bindings.setdefault(stage["name"], {})[name] = (str(path), digest.hexdigest())
    return bindings
