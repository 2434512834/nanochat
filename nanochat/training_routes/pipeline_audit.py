"""Cross-stage restrictions for a formal manifest, evaluated before any update."""
import argparse
import hashlib
from pathlib import Path

from data.session_identity import SESSION_VERSION
from .admission import SplitGuard, document_ids, parse_training_row, reward_question_inventory


def imported_reward(stage, *, session_isolation=False):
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
    prompts = hashes(state.get("prompts"))
    prompts.update("reward_question:" + key for key in reward_question_inventory(state))
    if session_isolation:
        if (state.get("session_isolation") != SESSION_VERSION or
                not isinstance(state.get("compact_prompts"), list) or
                len(state["compact_prompts"]) != len(state["prompts"])):
            raise ValueError("Imported reward head lacks a matching session inventory")
        prompts.update(hashes(state["compact_prompts"]))
    return hashlib.sha256(raw).hexdigest(), prompts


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
                or set(flags) & {"--output", "--source-dir", "--source-step", "--expected-data-sha256"}):
            raise ValueError("Automatic reward training needs unique kind, train and validation options")
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        kinds = ("pair", "outcome") if stage.get("mode") == "dpo" else ("process", "outcome")
        parser.add_argument("--kind", choices=kinds, required=True)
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
    raw = stage["args"]
    if stage["mode"] == "cpt":
        from nanochat.data_profile import expand_data_profile
        raw = expand_data_profile(parser, "cpt", raw)
    args, _ = parser.parse_known_args(raw)
    yield "train", args.train, False
    yield "validation", args.validation, True
    seen = {"train", "validation", "replay", "replay_validation", "schedule"}
    for name, path in args.task:
        if name in seen:
            raise ValueError(f"Duplicate or reserved dataset label: {name}")
        seen.add(name)
        yield name, path, False
    if getattr(args, "replay", None):
        yield "replay", args.replay, False
    if getattr(args, "replay_validation", None):
        yield "replay_validation", args.replay_validation, True


def audit_stage_splits(stages, dev_cases=(), *, continual_paths=(), reward_prompts=(), sft_rows=None,
                       session_isolation=False, parquet_view=None, repair_train=(), inventory=None, history=None,
                       current_sources=()):
    from .session_audit import scan_view
    from .data_exposure import TEST_ROLES, check_sources, require_test_independence
    if type(session_isolation) is not bool or (parquet_view is not None and not session_isolation):
        raise ValueError("Parquet session checks require session_isolation")
    historical_sources = history["sources"] if history is not None else ()
    historical_test, current_test = set(), set()
    check_sources((source for source in historical_sources if source["data_role"] in TEST_ROLES),
                  historical_test, train=False)
    check_sources((source for source in current_sources if source["data_role"] in TEST_ROLES),
                  current_test, train=False)
    current_visible = [source for source in current_sources if source["data_role"] not in TEST_ROLES]
    session_isolation = session_isolation or bool(historical_test or current_test)
    sources = [(stage, *item) for stage in stages for item in stage_sources(stage)]
    reward_prompts = set(reward_prompts)
    normalized = {bytes.fromhex(key.removeprefix("reward_question:"))
                  for key in reward_prompts if key.startswith("reward_question:")}
    plain_prompts = {key for key in reward_prompts if not key.startswith("reward_question:")}
    check_rewards = bool(normalized) or any(stage.get("kind") in ("pair", "outcome", "process")
                                             for stage, *_ in sources)
    held_out = set()
    guard = SplitGuard("dpo", held_out=held_out, reward=check_rewards, session_isolation=session_isolation)
    for case in dev_cases:
        entry = dict(prompt=case["messages"], group_id=case.get("family_id"),
                     sample_id=case.get("sample_id"), parent_id=case.get("parent_id"),
                     semantic_cluster=case.get("semantic_cluster"), source_document=list(document_ids(case)))
        if session_isolation:
            entry = dict(case, prompt=case["messages"], group_id=case.get("group_id", case.get("family_id")))
        guard.check(entry, True)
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
        if validation:
            check_sources(current_visible, held_out, train=False)
        else:
            require_test_independence(held_out, current_test | historical_test)
            held_out.update(current_test | historical_test)
            check_sources(historical_sources, held_out, train=True)
            check_sources((source for source in historical_sources if source["data_role"] not in TEST_ROLES),
                          held_out, train=False)
            check_sources(current_visible, held_out, train=True)
        if parquet_view is not None:
            test_keys = scan_view(parquet_view, held_out, validation, inventory, dev_keys=dev_keys)
            if validation:
                current_test.update(test_keys)
        if not validation:
            repair = SplitGuard("dpo", held_out=held_out, reward=check_rewards, session_isolation=session_isolation)
            for row in repair_train:
                repair.check(row, False)
        if sft_rows is not None:
            # Every user turn can condition a supervised answer. Never
            # admit a training turn shared with any native or local held-out set.
            local = SplitGuard("distill", held_out=held_out, reward=check_rewards, session_isolation=session_isolation)
            for row in sft_rows[int(validation)]:
                fields = ("messages", "group_id", "parent_id", "sample_id", "semantic_cluster")
                entry = {k: row[k] for k in fields if k in row}
                if session_isolation:
                    entry.update({k: v for k, v in row.items() if k not in ("prompt", "response")})
                else:
                    entry["source_document"] = list(document_ids(row))
                local.check(entry, validation)
        if not validation and (any(("reward_question", key) in held_out for key in normalized)
                               or any(("prompt", bytes.fromhex(key)) in held_out
                                      or (session_isolation and ("compact_prompt", key) in held_out)
                                      for key in plain_prompts)):
            raise ValueError("Imported reward head overlaps held-out prompts")
        for cfg in plans:
            from .continual import files, register
            for _,split,file in files(cfg):
                if (split == "validation") == validation:
                    for line in file.read_bytes().splitlines():
                        if line.strip():
                            register(held_out, parse_training_row(line), validation,
                                     session_isolation=session_isolation, reward=check_rewards)
        for stage, name, path, held in sources:
            if validation != held:
                continue
            path = Path(path).resolve()
            reward = stage.get("kind") in ("pair", "outcome", "process")
            mode = "dpo" if name == "train" and stage.get("teacher_prompt_source") else stage["mode"]
            guard = SplitGuard(mode, held_out=held_out, include_documents=True,
                               session_isolation=session_isolation,
                               reward=reward or (validation and check_rewards))
            digest = hashlib.sha256()
            records = 0
            with path.open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    digest.update(line)
                    if not line.strip():
                        continue
                    try:
                        row = parse_training_row(line)
                        records += 1
                        if session_isolation and not held and row.get("split", "train") != "train":
                            raise ValueError("Forbidden non-training split")
                        if session_isolation and held and row.get("split") in ("train", "test", "sealed_test", "ood"):
                            raise ValueError("Forbidden validation split")
                        if held and reward:
                            # Head selection must not use the promotion suite.
                            dev_row = {key: value for key, value in row.items() if key != "split"}
                            SplitGuard("dpo", held_out=dev_keys, reward=True,
                                       session_isolation=session_isolation).check(dev_row, False)
                        guard.check(row, held)
                    except (KeyError, ValueError, TypeError) as exc:
                        raise ValueError(f"{stage['name']} {path}:{number}: {exc}") from exc
            if session_isolation and not records:
                raise ValueError(f"Empty stage source: {path}")
            bindings.setdefault(stage["name"], {})[name] = (str(path), digest.hexdigest())
    return bindings
