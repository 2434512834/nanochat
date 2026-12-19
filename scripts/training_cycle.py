"""Version 2 curriculum. Only promoted model IDs may feed the next stage."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from contextlib import contextmanager

from filelock import FileLock

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, _verify_candidate_checkpoint, find_last_step
from eval.promotion import assess
from eval import capabilities
from eval.fixed_scoring import load_suite, sha256_file
from nanochat.training_routes.pipeline_audit import audit_stage_splits

ORDER = ("tokenizer", "base", "indexer", "cpt", "context", "sft", "distill", "rlvr", "joint", "agent", "dpo")
NATIVE = {"agent": "rlvr", "context": "cpt", "joint": "rlvr", "cpt": "cpt", "distill": "distill",
          "dpo": "dpo", "rlvr": "rlvr"}


def publish(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def validate(spec):
    if "context_checks" in spec:
        from eval.context_curriculum import validate_checks
        validate_checks(spec["context_checks"])
    stages = spec["stages"]
    modes = [s["mode"] for s in stages]
    if modes[:2] != ["tokenizer", "base"] or modes != sorted(modes, key=ORDER.index):
        raise ValueError("Expected tokenizer, base, then ordered curriculum stages")
    if any(modes.count(m) > 1 for m in ORDER if m not in ("context", "cpt")):
        raise ValueError("Only context and cpt stages may repeat")
    for i, s in enumerate(stages):
        args = s.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError("Stage arguments must be strings")
        options = {a.split("=")[0] for a in args}
        if options & {"--model-tag", "--num-iterations", "--model-step", "--init-source", "--output-dir",
                      "--resume-step", "--resume-from-step", "--load-optimizer"}:
            raise ValueError("The cycle manages checkpoint selection and steps")
        if i and (type(s.get("steps")) is not int or s["steps"] < 1):
            raise ValueError("Expected positive stage steps")
        if s["mode"] == "indexer":
            if args or not all(s.get(k) for k in ("train", "validation")):
                raise ValueError("Indexer uses train and validation fields without extra args")
            if not 0 < s.get("min_mass", 0) <= 1:
                raise ValueError("Indexer needs a positive min_mass threshold")
        if s["mode"] == "context" and "--extend-context-to" not in options:
            raise ValueError("Context stage requires --extend-context-to")
        if s["mode"] == "joint" and "--task" not in options:
            raise ValueError("Joint training requires extra --task datasets")
        if "generate" in s and ("--train" in options or s["mode"] != "distill"):
            raise ValueError("generate supplies --train for distill only")
        if "processes" in s and (s["mode"] not in NATIVE or type(s["processes"]) is not int
                                 or s["processes"] < 1):
            raise ValueError("processes is for native post-base stages only")
        if s.get("optional") and s["mode"] not in ("distill", "dpo", "joint", "rlvr", "agent"):
            raise ValueError("Only post-training stages may be skipped on regression")
        if "reward" in s:
            if s["mode"] not in ("rlvr", "joint", "agent") or "--online-reward" in options:
                raise ValueError("Automatic reward heads require RLVR without --online-reward")
            if not 0 <= s["reward"]["min_accuracy"] <= 1:
                raise ValueError("Invalid reward threshold")
    gates = spec["evaluations"]
    if not gates:
        raise ValueError("At least one development suite is required")
    for gate in gates:
        for key in ("min_accuracy", "max_drop"):
            if type(gate[key]) not in (int, float) or not 0 <= gate[key] <= 1:
                raise ValueError("Invalid development thresholds")
    return stages


def execute(module, args):
    subprocess.run([sys.executable, "-m", "scripts." + module, *args], check=True)


def train_direct(stage, output, previous):
    mode = stage["mode"]
    args = [*stage.get("args", []), "--num-iterations", str(stage["steps"]), "--model-tag", output.name]
    if any(output.glob("meta_*.json")):
        step = find_last_step(output, purpose="model")
        if step == stage["steps"]:
            return
        if step > stage["steps"]:
            raise ValueError("Unexpected checkpoint past planned step")
        args.extend(["--resume-from-step" if mode == "base" else "--resume-step", str(step)])
    if mode == "sft":
        args.extend(["--init-source", previous["family"], "--model-step", str(previous["step"]),
                     "--load-optimizer", "0"])
    execute("base_train" if mode == "base" else "chat_sft", args)


@contextmanager
def base_directory(root):
    previous = os.environ.get("NANOCHAT_BASE_DIR")
    os.environ["NANOCHAT_BASE_DIR"] = str(root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("NANOCHAT_BASE_DIR", None)
        else:
            os.environ["NANOCHAT_BASE_DIR"] = previous


def run_cycle(spec, run_native, evaluate, gate_rejected):
    stages = validate(spec)
    root = Path(spec["run_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".cycle.lock"), timeout=0), base_directory(root):
        plan = root / "plan.json"
        if not plan.exists():
            if any(p.name != ".cycle.lock" for p in root.iterdir()):
                raise ValueError("New curriculum requires a fresh run_dir")
            publish(plan, spec)
        if json.loads(plan.read_bytes()) != spec:
            raise ValueError("Plan changed. Use a fresh run_dir")
        gates = spec["evaluations"]
        cases = [c for g in gates for c in load_suite(g["suite"], expected_sha256=g["sha256"])[0]]
        matrix = spec.get("capabilities")
        if "capabilities" in spec:
            cases.extend(capabilities.validate(matrix))
        anchor = None
        stages = [dict(s) for s in stages]
        native = [dict(s, name=str(i), mode=NATIVE[s["mode"]]) for i, s in enumerate(stages)
                  if s["mode"] in NATIVE]
        for i, stage in enumerate(stages):
            if "generate" in stage:
                targets = root / f"teacher-{i}.jsonl"
                if not targets.exists():
                    execute("kd_generate", [*stage["generate"], "--output", str(targets)])
                stage["args"] = [*stage["args"], "--train", str(targets)]
                next(s for s in native if s["name"] == str(i))["args"] = stage["args"]
        for i, stage in enumerate(stages):
            if stage["mode"] == "indexer":
                native.append(dict(name=str(i), mode="cpt", args=[
                    "--train", stage["train"], "--validation", stage["validation"]]))
        audit_stage_splits(native, cases)
        if not (root / "tokenizer").exists():
            execute("tok_train", stages[0].get("args", []))
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        sample = "中文 test 123\n"
        if tok.decode(tok.encode(sample)) != sample:
            raise ValueError("Tokenizer roundtrip failed")
        previous = None
        accepted = []
        baseline = {}
        for i, stage in enumerate(stages[1:], 1):
            mode = stage["mode"]
            family = "cpt" if mode == "indexer" else NATIVE.get(mode, mode)
            tag = Path(previous["dir"]).name if mode == "sft" else f"stage{i}"
            output = root / CHECKPOINT_FAMILIES.get(family, "rlvr_checkpoints") / tag
            step = stage["steps"]
            if mode == "indexer":
                if not any(output.glob("meta_*.json")):
                    args = ["--source-dir", previous["dir"], "--source-step", str(previous["step"]),
                            "--output-dir", str(output), "--expected-steps", str(step),
                            "--data", stage["train"], "--validation", stage["validation"],
                            "--min-mass", str(stage["min_mass"]), "--device", stage.get("device", "cpu")]
                    if "initial_k" in stage:
                        args.extend(["--initial-k", str(stage["initial_k"])])
                    execute("indexer_train", args)
                info = _verify_candidate_checkpoint(output, step, purpose="model")
                if (info.get("indexer_parent") != previous["checkpoint_id"] or
                        info.get("indexer_train_sha256") != sha256_file(stage["train"]) or
                        info.get("indexer_validation_sha256") != sha256_file(stage["validation"])):
                    raise ValueError("Indexer source or dataset changed")
            elif mode in NATIVE:
                args = list(stage.get("args", []))
                if mode == "agent":
                    args[:0] = ["--require-agent-steps", "--verifier=mixed"]
                elif mode == "joint":
                    args.insert(0, "--verifier=mixed")
                source = {"dir": previous["dir"], "step": previous["step"]}
                if "reward" in stage:
                    import torch
                    head = root / f"reward-{i}.pt"
                    if not head.exists():
                        execute("reward_train", [*stage["reward"]["args"], "--source-dir", source["dir"],
                                                "--source-step", str(source["step"]), "--output", str(head)])
                    metrics = torch.load(head, map_location="cpu", weights_only=True)
                    if any(sha256_file(p) != digest for p, digest in metrics["inputs"].items()):
                        raise ValueError("Reward inputs changed")
                    if not metrics["accuracy"] >= stage["reward"]["min_accuracy"]:
                        publish(root / f"decision-{i}.json", dict(passed=False, reason="reward", parent=previous))
                        if stage.get("optional"):
                            continue
                        raise ValueError("Reward validation failed")
                    args.extend(["--online-reward", str(head)])
                item = dict(name=str(i), mode=family, args=args, steps=step, output_dir=str(output),
                            gates=stage.get("gates", []), processes=stage.get("processes", 1))
                manifest = root / f"stage-{i}.json"
                publish(manifest, dict(version=1, source=source, profile="formal", stages=[item]))
                try:
                    run_native(manifest)
                except gate_rejected as error:
                    publish(root / f"decision-{i}.json", dict(passed=False, reason=str(error), parent=previous))
                    if stage.get("optional"):
                        continue
                    raise
            else:
                train_direct(stage, output, previous)
            uid = _verify_candidate_checkpoint(output, step, purpose="model")["checkpoint_id"]
            scores = []
            for j, gate in enumerate(gates):
                with TemporaryDirectory(dir=root) as temp:
                    report = evaluate(gate, output, step, uid, Path(temp))
                    result = json.loads(report.read_bytes())
                    publish(root / f"eval-{i}-{j}.json", result)
                    scores.append(result["scoring"]["normalized"]["overall"]["accuracy"])
            record = dict(mode=mode, family=family, dir=str(output), step=step,
                          checkpoint_id=uid, scores=scores, mean=sum(scores)/len(scores))
            passed = assess(gates, scores, previous)
            record["best_scores"] = ([max(a, b) for a, b in zip(previous["best_scores"], scores)]
                                     if previous else scores)
            if matrix:
                result_path = root / f"capabilities-{i}.json"
                candidate = capabilities.evaluate(matrix, output, step, uid, result_path, anchor)
                record["capability_report"] = str(result_path)
                record["capability_failures"] = candidate["failures"]
                passed = passed and candidate["passed"]
            if "context_checks" in spec and mode in ("base", "indexer", "cpt", "context"):
                from eval.context_curriculum import evaluate_checkpoint
                report = evaluate_checkpoint(output, step, uid, spec["context_checks"], baseline)
                publish(root / f"context-{i}.json", report)
                record["context_failures"] = report["failures"]
                passed = passed and not report["failures"]
                if passed:
                    # Compare to the best score so far per task, preventing cumulative drift.
                    for key, level in report["levels"].items():
                        old = baseline.get(key, {}).get("scores", {})
                        baseline[key] = dict(level, scores={k:max(v, old.get(k, 0))
                                                           for k, v in level["scores"].items()})
            publish(root / f"decision-{i}.json", dict(candidate=record, passed=passed, parent=previous))
            if not passed:
                if stage.get("optional"):
                    continue
                raise ValueError(f"{mode} failed evaluation. Previous promotion retained")
            if matrix:
                anchor = candidate
            previous = record
            accepted.append(record)
            publish(root / "promoted.json", previous)
        best = max(accepted, key=lambda x: x["mean"])
        publish(root / "best.json", best)
        print(json.dumps(best))
        return best
