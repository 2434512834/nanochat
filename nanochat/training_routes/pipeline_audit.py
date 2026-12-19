"""Cross-stage restrictions for a formal manifest, evaluated before any update."""
import argparse
import hashlib
import json
from pathlib import Path

from .admission import SplitGuard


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


def audit_stage_splits(stages, dev_cases=(), *, continual_paths=()):
    sources = [(stage, *item) for stage in stages for item in stage_sources(stage)]
    held_out = set()
    guard = SplitGuard("dpo", held_out=held_out)
    for case in dev_cases:
        guard.check({"prompt": case["messages"], "group_id": case.get("family_id"),
                     "sample_id": case.get("sample_id"), "parent_id": case.get("parent_id")}, True)
    bindings = {}
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--continual-config")
    plans = set(continual_paths)
    for stage in stages:
        cfg = parser.parse_known_args(stage["args"])[0].continual_config
        if cfg:
            plans.add(cfg)
    for validation in (True, False):
        for cfg in plans:
            from .continual import files, register
            for _,split,file in files(cfg):
                if (split == "validation") == validation:
                    for line in file.read_bytes().splitlines():
                        if line.strip():
                            register(held_out,json.loads(line),validation)
        for stage, name, path, held in sources:
            if validation != held:
                continue
            path = Path(path).resolve()
            guard = SplitGuard(stage["mode"], held_out=held_out, include_documents=True)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    digest.update(line)
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("Expected a JSON object")
                        guard.check(row, held)
                    except (KeyError, ValueError, TypeError) as exc:
                        raise ValueError(f"{stage['name']} {path}:{number}: {exc}") from exc
            bindings.setdefault(stage["name"], {})[name] = (str(path), digest.hexdigest())
    return bindings
