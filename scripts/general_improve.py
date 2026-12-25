"""General rejection sampling and iterative supervised/preference training."""
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.fixed_scoring import sha256_file
from eval.promotion import GateRejected, improves, preference_gates
from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes.budgets import _replace, positive
from nanochat.training_routes.mining import (
    isolate, metrics, mining_options, predict, read_split, select, validation_rows,
)
from nanochat.training_routes.pipeline_audit import audit_stage_splits
from scripts.self_improve import source_id, write_rows
from scripts.stage_pipeline import run_pipeline
from scripts.training_cycle import publish


def inputs(spec, expected=None):
    actions = spec.get("actions", ["rft", "dpo"])
    if actions not in (["rft"], ["dpo"], ["rft", "dpo"]):
        raise ValueError("Select rft, dpo, or rft followed by dpo")
    sets, hashes = {}, {}
    for split in ("train", "validation", "dev", "test"):
        if split == "test" and split not in spec:
            continue
        sets[split], hashes[split] = read_split(
            spec[split], split, paired=split == "validation" and "dpo" in actions,
            expected=expected[split] if expected else None)
    isolate(*sets.values())
    return sets, hashes


def _write(folder, train, valid, mode):
    paths = {}
    for key, rows in (("train", train), ("validation", validation_rows(valid, mode))):
        path = folder / f"{mode}-{key}.jsonl"
        write_rows(path, rows)
        paths[key] = str(path)
    return paths


def prepare_stage(stage, source, bindings, folder, index):
    """V2 replay uses the immutable generated dataset, never a second random draw."""
    cfg = mining_options(stage["mine"])
    mode = stage["mode"]
    identity = dict(source=source["checkpoint_id"], settings=cfg, mode=mode, index=index,
                    inputs={key: digest for key, (_, digest) in bindings.items()})
    if not folder.exists():
        train, valid = [read_split(bindings[k][0], k, expected=bindings[k][1],
                                   paired=k == "validation" and mode == "dpo")[0]
                        for k in ("train", "validation")]
        isolate(train, valid)
        selected, stats = select(train, predict(source, train, cfg, iteration=index), cfg)
        with TemporaryDirectory(dir=folder.parent) as temp:
            staged = Path(temp) / "data"
            staged.mkdir()
            paths = _write(staged, selected[mode], valid, mode)
            publish(staged / "mining.json", dict(identity=identity, stats=stats, retained=len(selected[mode]),
                                                hashes={k: sha256_file(p) for k, p in paths.items()}))
            staged.rename(folder)
    record = parse_training_row((folder / "mining.json").read_bytes())
    if record["identity"] != identity:
        raise ValueError("The mining inputs or parent changed")
    rewritten = {"args": list(stage["args"])}
    for key in ("train", "validation"):
        path = folder / f"{mode}-{key}.jsonl"
        if sha256_file(path) != record["hashes"][key] or sha256_file(bindings[key][0]) != bindings[key][1]:
            raise ValueError("Mined dataset or source changed")
        _replace(rewritten, key, str(path))
    return rewritten["args"] if record["retained"] else None


def _stage(spec, cfg, folder, mode, selected, valid, index):
    paths = _write(folder, selected, valid, mode)
    args = ["--train", paths["train"], "--validation", paths["validation"],
            "--device", cfg["device"], "--seed", str(cfg["seed"] + index), "--lr", str(spec.get("lr", 1e-5))]
    for key in ("compute_dtype", "continual_config"):
        if key in spec:
            args.extend(["--" + key.replace("_", "-"), spec[key]])
    gates = [dict(split="validation", metric="loss", op="max_increase", value=spec.get("max_loss_increase", 0))]
    if mode == "dpo":
        gates.extend(preference_gates())
    return dict(name=f"round-{index}-{mode}", mode=mode, steps=spec["steps"], args=args, gates=gates,
                processes=spec.get("processes", 1), output_dir=str(folder / mode))


def run(spec, *, promotion_check=None, audit_stage=None, expected=None):
    rounds = positive(spec["rounds"], "rounds")
    patience = positive(spec.get("patience", 1), "patience")
    positive(spec["steps"], "steps")
    positive(spec.get("processes", 1), "processes")
    options = dict(spec.get("mine", {}))
    if "device" in spec:
        options["device"] = spec["device"]
    cfg = mining_options(options)
    sets, hashes = inputs(spec, expected)
    train, valid = sets["train"], sets["validation"]
    modes = ["distill" if action == "rft" else "dpo" for action in spec.get("actions", ["rft", "dpo"])]
    best = source_id(spec["source"])
    if spec["source"].get("checkpoint_id", best["checkpoint_id"]) != best["checkpoint_id"]:
        raise ValueError("Initial checkpoint changed")
    root = Path(spec["run_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    publish(root / "plan.json", dict(spec, inputs=hashes, source=best))

    def assess(source, split):
        rows = sets[split]
        return metrics(rows, predict(source, rows, cfg), cfg)

    def check_inputs():
        if any(sha256_file(spec[key]) != digest for key, digest in hashes.items()):
            raise ValueError("Improvement inputs changed since admission")

    probes = [dict(row, messages=row["prompt"], family_id=row.get("group_id", row.get("family_id")))
              for key, rows in sets.items() if key != "train" for row in rows]
    replay = [spec["continual_config"]] if "continual_config" in spec else []
    audit_stage_splits([], probes, repair_train=train, continual_paths=replay, session_isolation=True)
    score = assess(best, "dev")
    publish(root / "best.json", dict(source=best, metrics=score))
    stale, reason = 0, "round_limit"
    for index in range(rounds):
        if score["accuracy"] == 1:
            reason = "perfect_dev"
            break
        check_inputs()
        folder = root / f"round-{index}"
        folder.mkdir()
        selected, stats = select(train, predict(best, train, cfg, iteration=index), cfg)
        publish(folder / "mining.json", dict(stats, parent=best["checkpoint_id"], inputs=hashes))
        missing = [mode for mode in modes if not selected[mode]]
        if missing:
            decision = dict(passed=False, reason="empty_mining", missing=missing)
        else:
            stages = [_stage(spec, cfg, folder, mode, selected[mode], valid, index) for mode in modes]
            audit_stage_splits(stages, probes, session_isolation=True)
            if audit_stage:
                for stage in stages:
                    audit_stage(stage)
            manifest = folder / "pipeline.json"
            publish(manifest, dict(version=1, profile="formal", source=best, stages=stages))
            try:
                run_pipeline(manifest)
            except GateRejected as exc:
                decision = dict(passed=False, reason=str(exc))
            else:
                candidate = source_id(dict(dir=stages[-1]["output_dir"], step=spec["steps"], family=modes[-1]))
                measured = assess(candidate, "dev")
                check_inputs()
                passed = improves(measured, score, protect_first_answer=True)
                if passed and promotion_check:
                    passed = promotion_check(candidate, index)
                decision = dict(passed=passed, source=candidate, metrics=measured, baseline=score)
                if passed:
                    best, score = candidate, measured
                    publish(root / "best.json", dict(source=best, metrics=score))
        publish(folder / "decision.json", decision)
        stale = 0 if decision["passed"] else stale + 1
        if stale >= patience:
            reason = decision.get("reason") if missing else "patience"
            break
    report = dict(source=best, metrics=score, reason=reason)
    if "test" in sets:
        report["test"] = assess(best, "test")
    check_inputs()
    publish(root / "result.json", report)
    return report
