"""Read-only audit of a training_cycle v2 run. Never invoke its launcher on evidence."""

import math
from pathlib import Path

from scripts.validation.training import _exact, _require


def _read(path):
    from nanochat.training_routes.admission import parse_training_row
    return parse_training_row(path.read_bytes())


def _positive(value, label):
    _require(type(value) is int and value > 0, f"Missing or invalid {label}")
    return value


def _stages(plan):
    from scripts.training_cycle import validate
    from scripts.mid_train import ORDER, apply_budget

    stages = list(validate(plan))
    if "mid_training" in plan:
        # compile_plan writes schedules. Reconstruct only the expected read-only stage list.
        recipe = plan["mid_training"]
        if "supervision_budget" in recipe:
            recipe = apply_budget(recipe, recipe["supervision_budget"])
        _require(tuple(row["name"] for row in recipe["stages"]) == ORDER, "Invalid MID stage order")
        pos = 3 if len(stages) > 2 and stages[2]["mode"] == "indexer" else 2
        stages[pos:pos] = [
            dict(row, mode="cpt", mid=True,
                 gates=[dict(split="validation", metric="loss", op="max_increase",
                             value=row.get("max_increase", 0)),
                        dict(split="replay_validation", metric="loss", op="max_increase",
                             value=recipe["max_replay_increase"])])
            for row in recipe["stages"]
        ]
    return stages


def _regrade(report, cases, identity, digest, tokenizer):
    from eval.fixed_scoring import fingerprint_protocol, summarize_results

    _require(report["model"]["checkpoint_id"] == identity, "Evaluation used another checkpoint")
    expected = fingerprint_protocol(suite_sha256=digest, tokenizer_sha256=tokenizer,
                                    checkpoint_id=identity, settings=report["protocol"]["settings"])
    _exact(report["protocol"], expected, "fixed_eval.protocol")
    items = report["items"]
    answers = {item["id"]: item["completion"] for item in items}
    _require(len(items) == len(answers), "Duplicate evaluation IDs")
    rescored = summarize_results(cases, answers)
    for method in ("strict", "normalized"):
        for key in ("overall", "by_domain"):
            _exact(rescored["scoring"][method][key], report["scoring"][method][key],
                   f"fixed_eval.{method}.{key}")
    for item, actual in zip(items, rescored["items"], strict=True):
        for key in ("id", "answer", "correct", "strict_correct", "normalized_correct"):
            _exact(actual[key], item[key], f"fixed_eval.{key}")
    return rescored["scoring"]["normalized"]


def _gates(root, plan, suites, index, entry, meta, anchor):
    from eval.promotion import assess, assess_stage, track_domains

    gates = plan["evaluations"]
    results = [_regrade(_read(root / f"eval-{index}-{i}.json"), cases, entry["checkpoint_id"],
                        digest, meta["tokenizer"]["sha256"])
               for i, (cases, digest) in enumerate(suites)]
    scores = [result["overall"]["accuracy"] for result in results]
    _exact(scores, entry["scores"], f"promotion {index} scores")
    _exact(sum(scores) / len(scores), entry["mean"], f"promotion {index} mean")
    rule = plan.get("stage_promotion", {}).get(entry["mode"])
    if rule:
        actual = assess_stage(entry["mode"], rule, meta)
        _exact(actual, entry["stage_promotion"], f"promotion {index} criterion")
        _require(actual["passed"], "Checkpoint failed the configured promotion gate")
        return anchor
    _require(assess(gates, scores, anchor), "Checkpoint did not reach the development threshold")
    best, failures = track_domains(gates, [result["by_domain"] for result in results], anchor)
    _require(not failures, f"Domain regression at {index}: {failures}")
    if best:
        _exact(best, entry["best_domains"], f"promotion {index} domains")
    prior = anchor["best_scores"] if anchor else scores
    _exact([max(a, b) for a, b in zip(scores, prior, strict=True)], entry["best_scores"],
           f"promotion {index} best scores")
    return entry


def _state(folder, step, mode, previous, expected_tokenizer):
    import torch
    from nanochat import checkpoint_manager as cm
    from nanochat.model_eligibility import require_eligible

    purpose = "model" if mode == "indexer" else "resume"
    meta = cm._verify_candidate_checkpoint(folder, step, purpose=purpose)
    require_eligible(meta)
    _require(meta["tokenizer"]["sha256"] == expected_tokenizer, "Tokenizer drift across stages")
    for rank in meta["optimizer_ranks"]:
        optimizer = cm._load_optimizer_checkpoint(folder, step, "cpu", rank, True, meta, mmap=True)
        _require(optimizer.get("state") and optimizer.get("param_groups"),
                 f"Optimizer state missing on rank {rank}")
        for group in optimizer["param_groups"]:
            _require(math.isfinite(group["lr"]) and group["lr"] >= 0, "Invalid learning rate")
        for state in optimizer["state"].values():
            for tensor in state.values():
                if torch.is_tensor(tensor):
                    _require(torch.isfinite(tensor).all().item(), "Nonfinite optimizer state")
    current = cm._read_model_state(folder, step, meta)
    _require(current, "Empty checkpoint")
    changed = 0
    for key, tensor in current.items():
        _require(torch.isfinite(tensor).all().item(), f"Nonfinite weight {key}")
        if previous and key in previous and tensor.shape == previous[key].shape:
            changed += int(not torch.equal(previous[key], tensor))
    if previous:
        _require(changed > 0, "No common parameter changed since the promoted parent")
    return meta, current, changed if previous else None


def _native(root, index, stage, parent, meta, row, seen):
    from eval.fixed_scoring import sha256_file
    from eval.promotion import enforce_gates, preference_gates
    from scripts.stage_pipeline import read_manifest, verify_teachers

    training = meta["stage_training"]
    _require(training["source"]["checkpoint_id"] == parent["checkpoint_id"], "Wrong stage parent")
    source, (record,) = read_manifest(root / f"stage-{index}.json")
    _require(source["step"] == parent["step"] and source["dir"] == parent["dir"]
             and record["steps"] == row["step"] and record["output_dir"] == row["dir"],
             "Stage manifest and promoted candidate disagree")
    _require(record["_formal"] and record["gates"], "No native validation gate")
    # read_manifest adds the mandatory preference floors for formal DPO.
    expected = preference_gates(stage["gates"]) if stage["mode"] == "dpo" else stage["gates"]
    _exact(expected, record["gates"], f"stage {index} gates")
    enforce_gates(str(index), training, record["gates"])
    verify_teachers(training)
    _require({"train", "validation"} <= training["inputs"].keys(), "Missing training split")
    for split, bound in training["inputs"].items():
        _require(sha256_file(bound["path"]) == bound["sha256"], f"Input drift on {split}")
    if stage.get("mid"):
        for split in ("train", "validation"):
            _require(sha256_file(stage[split]) == training["inputs"][split]["sha256"],
                     f"MID {split} does not match the frozen plan")
    if "reward" in stage:
        from scripts.reward_train import load_head
        head, digest, _ = load_head(root / f"reward-{index}.pt", parent["checkpoint_id"], "cpu",
                                    kinds=("process", "outcome"), width=meta["model_config"]["n_embd"])
        _require(digest == training["settings"]["reward_sha256"] and len(head["inputs"]) == 2
                 and all(sha256_file(p) == h for p, h in head["inputs"].items())
                 and stage["reward"]["min_accuracy"] <= head["accuracy"] <= 1
                 and math.isfinite(head["loss"]), "Reward inputs, validation, or binding changed")
        row["reward_visits"] = _positive(head["example_visits"], "reward visits")
        seen.add("reward")
    budget = training.get("budget", {})
    exposure = training.get("exposure", {})
    row["targets"] = budget.get("supervised_tokens", budget.get("policy_tokens", exposure.get("supervised_tokens")))
    row["exposures"] = exposure.get("sequences", budget.get("sampled_trajectories"))
    for field in ("targets", "exposures"):
        if row[field] is not None:
            _positive(row[field], field)
    if "supervised_tokens" in budget and "supervised_tokens" in exposure:
        _require(budget["supervised_tokens"] == exposure["supervised_tokens"], "Supervision budget drift")


def _audit_stage(root, index, stage, entry, parent, meta, seen):
    from eval.fixed_scoring import sha256_file
    from scripts.training_cycle import verify_sft_parent, sft_evaluation_complete

    mode = entry["mode"]
    row = dict(mode=mode, step=entry["step"], dir=entry["dir"], checkpoint_id=entry["checkpoint_id"])
    if mode == "base":
        _require(parent is None and meta["optimization_run"]["status"] == "complete"
                 and meta["optimization_run"]["terminal_work_complete"] is True, "Incomplete BASE")
        totals = meta["loop_state"]["cumulative_data_metrics"]
        row["targets"] = _positive(totals["supervised_tokens"], "BASE targets")
        row["exposures"] = _positive(totals["documents_packed"], "BASE document count")
        _require(meta["training_schedule"]["num_iterations"] == entry["step"], "Partial BASE schedule")
    elif mode == "indexer":
        _require(meta["indexer_parent"] == parent["checkpoint_id"], "Wrong indexer parent")
        for split in ("train", "validation"):
            _require(sha256_file(stage[split]) == meta[f"indexer_{split}_sha256"], f"Indexer {split} drift")
        _require(stage["min_mass"] <= meta["indexer_quality"]["sparse_mass"] <= 1, "Indexer gate failed")
    elif mode == "sft":
        directory = Path(entry["dir"])
        verify_sft_parent(directory, entry["step"], parent["checkpoint_id"])
        _require(sft_evaluation_complete(directory, entry["step"]), "SFT evaluation pending")
        state = meta["sft_resume"]
        row["targets"] = _positive(state["committed_targets"], "SFT targets")
        row["exposures"] = _positive(state["committed_examples"], "SFT examples")
        _require(row["targets"] == meta["sft_coverage"]["effective_targets"]
                 and row["exposures"] == meta["sft_coverage"]["committed_examples"]
                 and state["data_fingerprint"] and math.isfinite(state["smooth_train_loss"]),
                 "Inconsistent SFT state")
        if any(arg.split("=", 1)[0] == "--reasoning-corpus" for arg in stage.get("args", [])):
            seen.add("reasoning_sft")
    else:
        _native(root, index, stage, parent, meta, row, seen)
    if "continual" in meta:
        retention = meta["continual"]
        _require(retention["best"] == entry["domain_best"]
                 and retention["history"][-1]["end"] == entry["domain_metrics"],
                 "Continual retention history mismatch")
        seen.add("continual")
    seen.add("mid" if stage.get("mid") else {"context": "cpt", "joint": "rlvr"}.get(mode, mode))
    return row


def audit_cycle(directory, requested):
    from eval.fixed_scoring import load_suite
    from nanochat.checkpoint_manager import tokenizer_sha256
    from nanochat.tokenizer import RustBPETokenizer

    root = Path(directory).resolve()
    plan = _read(root / "plan.json")
    _require(plan["version"] == 2 and Path(plan["run_dir"]).resolve() == root, "Wrong cycle identity")
    stages = _stages(plan)
    suites = [load_suite(g["suite"], expected_sha256=g["sha256"]) for g in plan["evaluations"]]
    tok = RustBPETokenizer.from_directory(root / "tokenizer")
    _require(tok.decode(tok.encode("中文 123")) == "中文 123", "Tokenizer roundtrip failed")
    digest = tokenizer_sha256(tok)
    seen = {"tokenizer"}
    parent = previous = anchor = None
    rows = []
    for index, stage in enumerate(stages[1:], 1):
        decision = _read(root / f"decision-{index}.json")
        _exact(decision["parent"], parent, f"decision-{index}.parent")
        if decision["passed"] is False and stage.get("optional"):
            continue
        _require(decision["passed"] is True, f"Stage {index} has no successful promotion")
        entry = decision["candidate"]
        step = _positive(entry["step"], "step")
        _require(entry["mode"] == stage["mode"] and entry.get("name") == stage.get("name")
                 and ("local_recipe" in stage or step == stage["steps"]), "Candidate differs from plan")
        folder = Path(entry["dir"]).resolve()
        _require(root in folder.parents, "Checkpoint outside the cycle")
        meta, previous, changed = _state(folder, step, entry["mode"], previous, digest)
        _require(meta["checkpoint_id"] == entry["checkpoint_id"], "Checkpoint identity changed")
        row = _audit_stage(root, index, stage, entry, parent, meta, seen)
        row["changed_tensors"] = changed
        anchor = _gates(root, plan, suites, index, entry, meta, anchor)
        _require(not any(entry.get(key) for key in ("domain_regressions", "context_failures",
                                                    "capability_failures")), "Promotion has unresolved failures")
        parent = entry
        rows.append(row)
    _require(rows, "No promoted checkpoints")
    _exact(_read(root / "promoted.json"), parent, "latest promotion")
    seen.add("evaluation")
    missing = sorted(set(requested) - seen)
    # Valid published states cannot prove transient gradients, a successful optimizer
    # restore or a real interruption. Require independent trajectory evidence.
    return dict(status="PARTIAL", metrics=dict(promotions=len(rows), missing=len(missing)),
                missing_stages=missing, checkpoints=rows, seen=sorted(seen),
                reason="Published states and gates checked. Live gradients and restart equivalence remain unverified.")
