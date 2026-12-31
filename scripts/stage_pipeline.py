"""Run a manifest of native training stages and gate checkpoint promotion."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

from nanochat.checkpoint_manager import _verify_candidate_checkpoint, find_last_step
from eval.promotion import GateRejected, PREFERENCE_RULES, enforce_gates, evaluate_dev, preference_gates
from eval import capabilities
from eval.fixed_scoring import sha256_file, load_suite
from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes.pipeline_audit import audit_stage_splits, stage_sources
from nanochat.training_routes.data_exposure import PROTOCOL, checkpoint_history
from nanochat.data_profile import expand_data_profile
from nanochat.training_ops.formal_registry import NATIVE, REGISTRY, canonical, option_values, validate_native_identity
from nanochat.training_ops.formal_registry import verify_native_identity


ENTRY_POINTS = {"cpt": "cpt_train", "distill": "distill_train", "dpo": "chat_dpo", "rlvr": "rlvr_train"}
MANAGED_OPTIONS = {"--source-dir", "--source-step", "--source-checkpoint-id", "--output-dir", "--steps",
                   "--resume", "--run-id", "--resume-step", "--pipeline-id", "--stage-kind",
                   "--expected-data-sha256"}


def read_manifest(path):
    manifest = parse_training_row(path.read_bytes())
    if manifest.get("version") != 1:
        raise ValueError("Expected a version 1 pipeline manifest")
    source, stages = manifest["source"], manifest["stages"]
    profile = manifest.get("profile", "diagnostic")
    if profile not in ("formal", "diagnostic"):
        raise ValueError("Unknown training profile")
    if type(source["step"]) is not int or source["step"] < 0:
        raise ValueError("Source step must be a nonnegative integer")
    if not isinstance(stages, list) or not stages:
        raise ValueError("The manifest requires at least one stage")
    directories = {Path(source["dir"]).resolve()}
    names = set()
    for stage in stages:
        if "continual_config" in manifest and not any(
                a.split("=",1)[0] == "--continual-config" for a in stage.get("args",[]) if isinstance(a,str)):
            stage["args"] = [*stage.get("args",[]),"--continual-config",manifest["continual_config"]]
        mode = canonical(stage.get("stage_mode", stage["mode"]))
        explicit = "stage_mode" in stage or "stage_contract" in stage or mode in ("context", "cold_start", "joint")
        if "stage_contract" in stage and (mode not in NATIVE or mode not in REGISTRY
                                          or stage["stage_contract"] != REGISTRY[mode].identity()):
            raise ValueError(f"Invalid stage contract for {mode}")
        if explicit and (mode not in NATIVE or mode not in REGISTRY
                         or canonical(stage["mode"]) not in (mode, NATIVE[mode])):
            raise ValueError(f"Incompatible native executor for {mode}")
        stage["mode"] = NATIVE.get(mode, mode)
        workers = stage.get("processes", 1)
        if type(workers) is not int or workers < 1:
            raise ValueError("processes must be a positive integer")
        if stage["mode"] not in ENTRY_POINTS or type(stage["steps"]) is not int or stage["steps"] < 1:
            raise ValueError("Expected a supported stage mode and positive step count")
        output = Path(stage["output_dir"]).resolve()
        name = stage["name"]
        if not isinstance(name, str) or not name.strip() or name in names or output in directories:
            raise ValueError("Stage names and checkpoint directories must be unique")
        directories.add(output)
        names.add(name)
        args = stage.get("args", [])
        if (not isinstance(args, list) or any(not isinstance(arg, str) for arg in args)
                or any(arg.split("=", 1)[0] in MANAGED_OPTIONS for arg in args)):
            raise ValueError(f"{name} args must be strings and cannot override pipeline checkpoint options")
        effective_args = (expand_data_profile(argparse.ArgumentParser(add_help=False), "cpt", args)
                          if stage["mode"] == "cpt" else args)
        validate_native_identity(mode, effective_args, production=explicit)
        if mode in ("agent", "joint"):
            if not option_values(args, "--verifier"):
                args = ["--verifier=mixed", *args]
            if mode == "agent" and "--require-agent-steps" not in args:
                args = ["--require-agent-steps", *args]
        # Preserve direct RLVR configs with explicit JointControl as Joint checkpoints.
        if profile == "formal" and not explicit and mode == "rlvr" and "--joint-policy" in args:
            mode = "joint"
            validate_native_identity(mode, args)
            if not option_values(args, "--verifier"):
                args = ["--verifier=mixed", *args]
            explicit = True
        if explicit:
            stage["_stage_kind"] = mode
        if mode == "context":
            stage["_context_target"] = int(option_values(effective_args, "--extend-context-to")[0])
        stage["args"] = args
        gates = stage.get("gates", [])
        if not isinstance(gates, list) or (profile == "formal" and not gates):
            raise ValueError(f"{name} requires evaluation gates in a formal pipeline")
        stage["_formal"] = profile == "formal"
        if any(not isinstance(g, dict) or not {"split", "metric", "op", "value"} <= g.keys()
               or type(g["value"]) not in (int, float) or not math.isfinite(g["value"]) for g in gates):
            raise ValueError(f"{name} has an invalid evaluation gate")
        if profile == "formal":
            if not any(g.get("split") == "validation" for g in gates):
                raise ValueError(f"{name} needs a primary validation gate")
            if any(a.split("=", 1)[0] == "--data-guard" for a in effective_args):
                options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
                options.add_argument("--data-guard")
                if options.parse_known_args(effective_args)[0].data_guard not in ("reject", "dedup"):
                    raise ValueError(f"{name} cannot disable formal data checks")
            else:
                stage["args"] = [*args, "--data-guard=reject"]
            if stage["mode"] == "dpo":
                stage["gates"] = gates = preference_gates(gates)
        for gate in gates:
            metric = gate["metric"]
            if not isinstance(metric, str):
                raise ValueError(f"{name} has an invalid evaluation gate")
            domain = metric.startswith("domain_accuracy_")
            if domain and (stage["mode"] != "rlvr" or "--joint-policy" not in args
                           or not metric.removeprefix("domain_accuracy_").strip()
                           or gate["split"] != "validation" or gate["op"] != "min"
                           or not 0 < gate["value"] <= 1):
                raise ValueError(f"{name} requires a positive joint validation domain floor")
            if metric in PREFERENCE_RULES:
                value = gate["value"]
                valid = (type(value) is int and value >= 1) if metric.endswith("_count") else 0 <= value <= 1
                if (stage["mode"] != "dpo" or gate["split"] != "validation"
                        or gate["op"] != PREFERENCE_RULES[metric] or not valid):
                    raise ValueError(f"{name} has an invalid preference gate")
            if profile == "formal" and (
                    (gate["metric"] == "loss" and gate["op"] == "min")
                    or (gate["metric"] == "verified_accuracy" and
                        (stage["mode"] != "rlvr" or gate["op"] != "min" or not 0 <= gate["value"] <= 1))
                    or (gate["split"] == "replay_validation" and stage["mode"] != "cpt")):
                raise ValueError(f"{name} has an incompatible formal gate")
            if gate["split"] == "replay_validation" and not any(
                    arg.split("=", 1)[0] == "--replay-validation" for arg in effective_args):
                raise ValueError(f"{name} replay gate requires --replay-validation")
            if (gate["split"] not in ("validation", "replay_validation")
                    or (not domain and metric not in ("loss", "verified_accuracy", *PREFERENCE_RULES))
                    or gate["op"] not in ("min", "max", "max_increase")
                    or type(gate["value"]) not in (int, float) or not math.isfinite(gate["value"])):
                raise ValueError(f"{name} has an invalid evaluation gate")
    if "dev_gate" in manifest:
        gate = manifest["dev_gate"]
        if profile != "formal" or not isinstance(gate, dict) or not {"suite", "sha256", "min_accuracy", "max_drop"} <= gate.keys():
            raise ValueError("dev_gate requires formal mode, suite, sha256, min_accuracy and max_drop")
        if any(type(gate[k]) not in (int, float) or not 0 <= gate[k] <= 1
               for k in ("min_accuracy", "max_drop", "max_domain_drop") if k in gate):
            raise ValueError("Invalid development thresholds")
        for stage in stages:
            stage["_dev_gate"] = gate
    return source, stages


def verify_teachers(record):
    references = list(record["settings"].get("extra_teachers", []))
    continual = record["settings"].get("continual_contract")
    if continual:
        config = Path(record["settings"]["continual_config"])
        if parse_training_row(config.read_bytes()) != continual["config"]:
            raise ValueError("Continual plan changed")
        for domain in continual["files"].values():
            for item in domain.values():
                if sha256_file(item["path"]) != item["sha256"]:
                    raise ValueError("Continual dataset changed")
        if "teacher" in continual:
            teacher = continual["teacher"]
            references.append(dict(teacher,checkpoint_dir=teacher["dir"]))
    if record.get("reference") is not None:
        references.append(record["reference"])
    for identity in references:
        directory = Path(identity["checkpoint_dir"])
        step = identity["step"]
        current = _verify_candidate_checkpoint(directory, step, purpose="model")
        expected_id = identity.get("checkpoint_id")
        if expected_id:
            matches = current.get("checkpoint_id") == expected_id
        else:
            matches = sha256_file(directory / f"model_{step:06d}.pt") == identity.get("model_sha256")
        if not matches:
            raise ValueError(f"Teacher/reference checkpoint changed at {directory}, step {step}")


def require_retention_evaluation(metadata, label):
    training = metadata.get("stage_training", {})
    if (training.get("retention_pending") is True
            or (training.get("settings", {}).get("retention_every") and not training.get("after"))):
        raise ValueError(f"{label} requires its terminal retention evaluation before promotion")


def run_pipeline(path, *, on_promotion=None):
    spec = parse_training_row(path.read_bytes())
    if "capabilities_file" in spec:
        if "capabilities" in spec:
            raise ValueError("Choose capabilities or capabilities_file")
        spec["capabilities"] = parse_training_row(Path(spec["capabilities_file"]).read_bytes())["capabilities"]
    if spec.get("version") == 2:
        from scripts.training_cycle import run_cycle
        return run_cycle(spec, run_pipeline, evaluate_dev, GateRejected)
    source, stages = read_manifest(path)
    gate = stages[0].get("_dev_gate")
    cases = load_suite(gate["suite"], expected_sha256=gate["sha256"])[0] if gate else []
    matrix = spec.get("capabilities")
    if "capabilities" in spec:
        cases.extend(capabilities.validate(matrix))
    audit_requested = stages[0].get("_formal") or any("expected_data_sha256" in stage for stage in stages)
    for stage in stages:
        if "expected_data_sha256" in stage:
            actual = {name: sha256_file(file) for name, file, _ in stage_sources(stage)}
            if not actual or actual != stage["expected_data_sha256"]:
                raise ValueError(f"{stage['name']} data differs from the pinned training views")
    source_dir, source_step = Path(source["dir"]).resolve(), source["step"]
    source_meta = _verify_candidate_checkpoint(source_dir, source_step, purpose="model")
    require_retention_evaluation(source_meta, "Pipeline source")
    if not source_meta.get("checkpoint_id"):
        raise ValueError("Pipeline requires a versioned source checkpoint with a checkpoint ID")
    if "checkpoint_id" in source and source["checkpoint_id"] != source_meta["checkpoint_id"]:
        raise ValueError("Pipeline source checkpoint changed")
    history = checkpoint_history(source_meta) if audit_requested else None
    if history and any("stage_contract" in stage for stage in stages):
        from nanochat.training_routes.data_exposure import require_strict_history
        require_strict_history(history)
    checked = (audit_stage_splits(stages, cases, session_isolation=True, history=history)
               if audit_requested else {})
    if gate or matrix:
        from tempfile import mkdtemp
        reports = Path(mkdtemp(prefix="dev-eval-", dir=path.parent))
        print(json.dumps({"development_reports": str(reports)}), flush=True)
    if matrix:
        anchor = capabilities.evaluate(matrix, source_dir, source_step, source_meta["checkpoint_id"],
                                       reports / "source.json")
    if gate:
        baseline = evaluate_dev(gate, source_dir, source_step, source_meta["checkpoint_id"], reports)
    for stage in stages:
        name, output, step = stage["name"], Path(stage["output_dir"]).resolve(), stage["steps"]
        kind = stage.get("_stage_kind")
        if kind == "cold_start" and not source_meta.get("sft_resume"):
            raise ValueError("Cold Start requires a verified SFT checkpoint")
        if kind == "context":
            target = stage["_context_target"]
            if target <= source_meta["model_config"]["sequence_len"]:
                raise ValueError("Context Extension must grow the parent context")
        identity = {
            "mode": stage["mode"], "args": stage.get("args", []), "steps": step,
            "output": str(output), "source_id": source_meta["checkpoint_id"],
        }
        if kind:
            identity["stage_contract"] = REGISTRY[kind].identity()
        workers = stage.get("processes", 1)
        if workers > 1:
            identity["processes"] = workers
        data_sha256 = {label: entry[1] for label, entry in checked.get(name, {}).items()}
        if checked:
            if data_sha256 != stage.get("expected_data_sha256", data_sha256):
                raise ValueError(f"{name} data differs from the pinned training views")
            identity["formal_split_protocol"] = PROTOCOL
            identity["data_sha256"] = data_sha256
            identity["gates"] = stage["gates"]
        pipeline_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()

        def verify_binding(metadata, *, complete=False):
            record = metadata.get("stage_training", {})
            if (record.get("settings", {}).get("pipeline_id") != pipeline_id
                    or record.get("source", {}).get("checkpoint_id") != source_meta["checkpoint_id"]):
                raise ValueError(f"{name} output does not belong to the requested pipeline stage")
            if kind:
                verify_native_identity(kind, record, complete=complete)
                if kind == "context" and metadata["model_config"]["sequence_len"] != target:
                    raise ValueError("Context Extension checkpoint has the wrong sequence length")
            if checked and set(record["inputs"]) - {"schedule"} != set(checked[name]):
                raise ValueError(f"{name} checkpoint inputs do not match the formal split audit")
            if checked and record["settings"].get("expected_data_sha256") != data_sha256:
                raise ValueError(f"{name} checkpoint lacks its consumed-data binding")
            for split, identity in record["inputs"].items():
                if checked and split != "schedule" and checked[name].get(split) != (identity["path"], identity["sha256"]):
                    raise ValueError(f"{name} input {split} differs from the formal split audit")
                if sha256_file(identity["path"]) != identity["sha256"]:
                    raise ValueError(f"{name} input {split} changed after the checkpoint was published")
            settings = record["settings"]
            if settings.get("online_reward") and sha256_file(settings["online_reward"]) != settings["reward_sha256"]:
                raise ValueError(f"{name} reward model changed")
            verify_teachers(record)
            return record

        final_path = output / f"meta_{step:06d}.json"
        if not final_path.is_file():
            command = [sys.executable, "-m", f"scripts.{ENTRY_POINTS[stage['mode']]}",
                       "--source-dir", str(source_dir), "--source-step", str(source_step),
                       "--source-checkpoint-id", source_meta["checkpoint_id"],
                       "--output-dir", str(output), "--steps", str(step), "--pipeline-id", pipeline_id]
            if kind:
                command.extend(("--stage-kind", kind))
            if output.is_dir() and any(output.glob("meta_*.json")):
                resume = find_last_step(output, purpose="resume")
                boundary = _verify_candidate_checkpoint(output, resume, purpose="resume")
                verify_binding(boundary)
                run_id = (boundary.get("run_identity") or {}).get("run_id")
                if stage["mode"] == "dpo" and run_id:
                    command.extend(("--resume", "--run-id", run_id))
                command.extend(("--resume-step", str(resume)))
            if workers > 1:
                command[1:1] = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={workers}"]
                command.extend(["--parallel", "data"])
            if checked:
                command.extend(["--expected-data-sha256", json.dumps(data_sha256, sort_keys=True)])
            if "stage_contract" in stage:
                command.append("--strict-data-isolation")
            subprocess.run(command + stage.get("args", []), check=True)

        metadata = _verify_candidate_checkpoint(output, step, purpose="model", verify_all_shards=stage["_formal"])
        training = verify_binding(metadata, complete=True)
        require_retention_evaluation(metadata, name)
        enforce_gates(name, training, stage.get("gates", []))
        if gate:
            evaluate_dev(gate, output, step, metadata["checkpoint_id"], reports, baseline)
        if matrix:
            result_path = reports / f"candidate-{pipeline_id}.json"
            candidate = capabilities.evaluate(matrix, output, step, metadata["checkpoint_id"], result_path, anchor)
            if not candidate["passed"]:
                raise GateRejected(f"{name} regressed on {candidate['failures']}: {result_path}")
            anchor = candidate
        print(json.dumps({"stage": name, "step": step, "checkpoint_id": metadata["checkpoint_id"],
                          "gate_status": "passed" if stage.get("gates") or matrix else "not_evaluated",
                          "metrics": training["after"]}), flush=True)
        source_dir, source_step, source_meta = output, step, metadata
        if on_promotion is not None and (stage.get("gates") or gate or matrix):
            record = dict(name=name, dir=str(output), step=step, checkpoint_id=metadata["checkpoint_id"])
            if kind:
                record["stage_contract"] = REGISTRY[kind].identity()
            on_promotion(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    with FileLock(str(manifest) + ".lock", timeout=0):
        run_pipeline(manifest)


if __name__ == "__main__":
    main()
