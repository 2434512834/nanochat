"""Train only on independently verified repairs. Never mine promotion data."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from eval.promotion import GateRejected, improves
from nanochat.checkpoint_manager import _verify_candidate_checkpoint
from nanochat.reasoning.scaling import Policy, normalize
from nanochat.reasoning.tasks import accepted, isolated, read_tasks
from scripts.reasoning_search import evaluate, generate_batch
from scripts.stage_pipeline import run_pipeline
from scripts.training_cycle import publish


def source_id(source):
    info = _verify_candidate_checkpoint(Path(source["dir"]), source["step"], purpose="model")
    from nanochat.model_eligibility import require_eligible
    require_eligible(info)
    return dict(source, checkpoint_id=info["checkpoint_id"])


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def target(row, text, origin):
    return dict(prompt=row["prompt"], response=text, teacher=origin,
                **{k:row[k] for k in ("group_id", "sample_id", "parent_id") if k in row})


def mine(rows, results, teacher=None, *, student_id="student", teacher_id="teacher"):
    buckets = defaultdict(list)
    failures, seen, signatures = Counter(), set(), set()
    stats = Counter()
    for i, (row, result) in enumerate(zip(rows, results, strict=True)):
        # The first attempt is greedy. An unfinished first attempt also counts as a failure.
        if accepted(row, result["first"]):
            continue
        domain = row.get("domain", "general")
        failures[domain] += 1
        d = result["difficulty"]
        tier = "easy" if d < .33 else "medium" if d < .67 else "hard"
        choices = []
        for sample in result["samples"]:
            if accepted(row, sample["text"]):
                choices.append((sample["text"], student_id))
            else:
                stats["rejected"] += 1
        if teacher is not None:
            valid = [s["text"] for s in teacher[i]["samples"] if accepted(row, s["text"])]
            if not valid:
                stats["teacher_failed"] += 1
                continue
            choices.extend((t, teacher_id) for t in valid)
        unique = {}
        for text, origin in choices:
            key = (normalize(row["prompt"]), normalize(text))
            if key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            unique[key[1]] = (text, origin)
        if not unique:
            stats["unresolved"] += 1
            continue
        # Prefer a new response pattern over repeats within this round.
        def priority(key):
            return (key[:48] in signatures, len(key))
        chosen = min(unique, key=priority)
        signatures.add(chosen[:48])
        buckets[domain,tier].append(target(row, *unique[chosen]))
    # Balance domains and difficulty without duplicating sparse examples.
    selected = []
    for j in range(max(map(len, buckets.values()), default=0)):
        for key in sorted(buckets, key=lambda k: (-failures[k[0]], k)):
            if j < len(buckets[key]):
                selected.append(buckets[key][j])
    return selected, dict(failures=dict(failures), counts=dict(stats),
                          selected={str(k):len(v) for k,v in buckets.items()})


def prompts(rows):
    return [{k:row[k] for k in ("prompt", "difficulty") if k in row} for row in rows]


def run(spec, *, promotion_check=None, audit_stage=None, expected=None):
    if spec.get("strategy") == "general":
        from scripts.general_improve import run as general_run
        return general_run(spec, promotion_check=promotion_check, audit_stage=audit_stage, expected=expected)
    if spec.get("strategy", "verified") != "verified":
        raise ValueError("Expected general or verified improvement strategy")
    protect_first = spec.get("protect_first_answer", False)
    if type(protect_first) is not bool:
        raise ValueError("protect_first_answer must be boolean")
    workers = spec.get("expert_processes", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive expert process count")
    compute_dtype = spec.get("compute_dtype")
    if compute_dtype not in (None, "bfloat16", "float32"):
        raise ValueError("Repair compute_dtype must be bfloat16 or float32")
    policy = Policy(**spec.get("search", {}))
    device = spec.get("device", "cpu")
    rounds, patience = spec["rounds"], spec.get("patience", 1)
    if any(type(v) is not int or v < 1 for v in (rounds, patience, spec["steps"])):
        raise ValueError("Expected positive rounds, patience and steps")
    train, val, dev = [read_tasks(spec[k], k) for k in ("train", "validation", "dev")]
    test = read_tasks(spec["test"], "test") if "test" in spec else []
    if "continual_config" in spec:
        from nanochat.training_routes.continual import files
        replay, held = [], []
        for _, split, path in files(spec["continual_config"]):
            for line in path.read_bytes().splitlines():
                if line.strip():
                    row = json.loads(line)
                    (replay if split == "train" else held).append(dict(row,prompt=row.get("prompt") or row.get("text")))
        isolated(train+replay, val, dev, test, held)
    else:
        isolated(train, val, dev, test)
    best = source_id(spec["source"])
    teacher = source_id(spec["teacher"]) if "teacher" in spec else None
    if teacher and teacher["checkpoint_id"] == best["checkpoint_id"]:
        raise ValueError("Teacher must differ from student")
    root = Path(spec["run_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    publish(root/"plan.json", spec)
    validation = root/"validation.jsonl"
    write_rows(validation, [target(r, r["answer"], "reference") for r in val])

    def assess(source):
        return evaluate(dev, generate_batch(source, prompts(dev), policy, device))

    score = assess(best)
    publish(root/"best.json", dict(source=best, metrics=score))
    stale = 0
    reason = "round_limit"
    for index in range(rounds):
        if score["accuracy"] == 1:
            reason = "perfect_dev"
            break
        folder = root/f"round-{index}"
        folder.mkdir()
        options = dict(explore=True, seed=42+index*100000)
        predictions = generate_batch(best, prompts(train), policy, device, **options)
        second = generate_batch(teacher, prompts(train), policy, device, **options) if teacher else None
        corrections = Counter()
        if spec.get("retry_failed", False):
            # Only training rows may use verifier feedback. Do not reveal the reference.
            retry = []
            for j, (row, result) in enumerate(zip(train, predictions, strict=True)):
                if not any(accepted(row, s["text"]) for s in result["samples"]):
                    retry.append(j)
            if retry:
                requests = [dict(prompt=train[j]["prompt"] + "\n上次回答未通过验证：\n"
                                 + (predictions[j]["samples"][0]["text"] if predictions[j]["samples"] else "未能在预算内完成回答。")
                                 + "\n重新检查各项约束和输出格式，独立重算并仅输出更正后的答案。",
                                 difficulty=1.) for j in retry]
                fixes = generate_batch(best, requests, policy, device, explore=True,
                                       seed=options["seed"]+50000)
                for j, fix in zip(retry, fixes, strict=True):
                    corrections["attempted"] += 1
                    corrections["tokens"] += fix["tokens"]
                    corrections["verified"] += int(any(accepted(train[j], s["text"]) for s in fix["samples"]))
                    predictions[j]["samples"].extend(fix["samples"])
        data, audit = mine(train, predictions, second, student_id=best["checkpoint_id"],
                           teacher_id=teacher["checkpoint_id"] if teacher else None)
        if "max_repairs" in spec:
            limit = spec["max_repairs"]
            if type(limit) is not int or limit < 1:
                raise ValueError("Expected a positive repair limit")
            data = data[:limit]
        publish(folder/"mining.json", dict(audit, retained=len(data), corrections=dict(corrections)))
        if not data:
            reason = "no_verified_repairs"
            break
        path = folder/"train.jsonl"
        write_rows(path, data)
        output = folder/"model"
        stage = dict(name="repair", mode="distill", steps=spec["steps"], output_dir=str(output),
                     args=["--train", str(path), "--validation", str(validation),
                           "--device", device, "--lr", str(spec.get("lr", 1e-5)),
                           "--seed", str(42+index)],
                     gates=[dict(split="validation", metric="loss", op="max_increase",
                                 value=spec.get("max_loss_increase", 0))])
        if workers > 1:
            stage["processes"] = workers
            stage["args"].extend(["--parallel=data", "--expert-parallel"])
        if compute_dtype:
            stage["args"].extend(["--compute-dtype", compute_dtype])
        manifest = folder/"pipeline.json"
        if "continual_config" in spec:
            stage["args"].extend(["--continual-config",spec["continual_config"]])
        if audit_stage:
            audit_stage(stage)
        publish(manifest, dict(version=1, profile="formal", source=best, stages=[stage]))
        try:
            run_pipeline(manifest)
        except GateRejected as error:
            decision = dict(passed=False, reason=str(error))
        else:
            candidate = source_id(dict(dir=str(output), step=spec["steps"]))
            metrics = assess(candidate)
            passed = improves(metrics, score, protect_first_answer=protect_first)
            if passed and promotion_check:
                passed = promotion_check(candidate, index)
            decision = dict(passed=passed, source=candidate, metrics=metrics)
            if passed:
                best, score = candidate, metrics
                publish(root/"best.json", dict(source=best, metrics=score))
        publish(folder/"decision.json", decision)
        stale = 0 if decision["passed"] else stale+1
        if stale >= patience:
            reason = "patience"
            break
    report = dict(source=best, metrics=score, reason=reason)
    if test:
        # End-of-run reporting only. Never passed to mining, stopping or promotion.
        report["test"] = evaluate(test, generate_batch(best, prompts(test), policy, device))
    publish(root/"result.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    from nanochat.training_routes.admission import parse_training_row
    print(json.dumps(run(parse_training_row(parser.parse_args().spec.read_bytes()))))
