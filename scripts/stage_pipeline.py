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
from nanochat.fixed_eval import sha256_file


ENTRY_POINTS = {"cpt": "cpt_train", "distill": "distill_train", "dpo": "chat_dpo"}
MANAGED_OPTIONS = {"--source-dir", "--source-step", "--output-dir", "--steps",
                   "--resume-step", "--pipeline-id"}


def read_manifest(path):
    manifest = json.loads(path.read_bytes())
    if manifest.get("version") != 1:
        raise ValueError("Expected a version 1 pipeline manifest")
    source, stages = manifest["source"], manifest["stages"]
    if type(source["step"]) is not int or source["step"] < 0:
        raise ValueError("Source step must be a nonnegative integer")
    if not isinstance(stages, list) or not stages:
        raise ValueError("The manifest requires at least one stage")
    directories = {Path(source["dir"]).resolve()}
    names = set()
    for stage in stages:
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
        for gate in stage.get("gates", []):
            if (gate["split"] not in ("validation", "replay_validation")
                    or gate["metric"] not in ("loss", "preference_accuracy")
                    or gate["op"] not in ("min", "max", "max_increase")
                    or type(gate["value"]) not in (int, float) or not math.isfinite(gate["value"])):
                raise ValueError(f"{name} has an invalid evaluation gate")
    return source, stages


def enforce_gates(name, training, gates):
    for gate in gates:
        split, metric, op, limit = (gate[key] for key in ("split", "metric", "op", "value"))
        value = (training.get("after") or {}).get(split, {}).get(metric)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{name} did not report {split}.{metric}")
        if op == "max_increase":
            baseline = training.get("before", {}).get(split, {}).get(metric)
            if type(baseline) not in (float, int) or not math.isfinite(baseline):
                raise ValueError(f"{name} did not report a baseline for {split}.{metric}")
            value -= baseline
        passed = value >= limit if op == "min" else value <= limit
        if not passed:
            raise ValueError(f"{name} failed gate {split}.{metric} ({op} {limit}, observed {value:.6g})")


def run_pipeline(path):
    source, stages = read_manifest(path)
    source_dir, source_step = Path(source["dir"]).resolve(), source["step"]
    source_meta = _verify_candidate_checkpoint(source_dir, source_step, purpose="model")
    if not source_meta.get("checkpoint_id"):
        raise ValueError("Pipeline requires a versioned source checkpoint with a checkpoint ID")
    for stage in stages:
        name, output, step = stage["name"], Path(stage["output_dir"]).resolve(), stage["steps"]
        identity = {
            "mode": stage["mode"], "args": stage.get("args", []), "steps": step,
            "output": str(output), "source_id": source_meta["checkpoint_id"],
        }
        pipeline_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()

        def verify_binding(metadata):
            record = metadata.get("stage_training", {})
            if (record.get("settings", {}).get("pipeline_id") != pipeline_id
                    or record.get("source", {}).get("checkpoint_id") != source_meta["checkpoint_id"]):
                raise ValueError(f"{name} output does not belong to the requested pipeline stage")
            for split, identity in record["inputs"].items():
                if sha256_file(identity["path"]) != identity["sha256"]:
                    raise ValueError(f"{name} input {split} changed after the checkpoint was published")
            return record

        final_path = output / f"meta_{step:06d}.json"
        if not final_path.is_file():
            command = [sys.executable, "-m", f"scripts.{ENTRY_POINTS[stage['mode']]}",
                       "--source-dir", str(source_dir), "--source-step", str(source_step),
                       "--output-dir", str(output), "--steps", str(step), "--pipeline-id", pipeline_id]
            if output.is_dir() and any(output.glob("meta_*.json")):
                resume = find_last_step(output, purpose="resume")
                verify_binding(_verify_candidate_checkpoint(output, resume, purpose="resume"))
                command.extend(("--resume-step", str(resume)))
            subprocess.run(command + stage.get("args", []), check=True)

        metadata = _verify_candidate_checkpoint(output, step, purpose="model")
        training = verify_binding(metadata)
        enforce_gates(name, training, stage.get("gates", []))
        print(json.dumps({"stage": name, "step": step, "checkpoint_id": metadata["checkpoint_id"],
                          "metrics": training["after"]}), flush=True)
        source_dir, source_step, source_meta = output, step, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    with FileLock(str(manifest) + ".lock", timeout=0):
        run_pipeline(manifest)


if __name__ == "__main__":
    main()
