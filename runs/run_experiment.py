"""Launch an experiment YAML using the existing nanochat training commands."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from uuid import uuid4

import yaml


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "runs" / "experiments"
# Also support direct invocation as python runs/run_experiment.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

FAMILIES = {"base": "base_checkpoints", "sft": "chatsft_checkpoints"}
MANAGED = {"model_tag", "init_model_tag", "model_step", "init_checkpoint_id", "init_source",
           "device_type", "resume", "resume_from_step", "resume_step", "run_id", "attempt_id",
           "diagnostic_init", "dataset_path", "sft_dataset_path", "tokenizer_dir"}


def mapping(value, *, label, allowed=None):
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    if allowed is not None and (unknown := value.keys() - allowed):
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(unknown))}")
    return value


def safe_name(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def relative_to_root(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty path string")
    return (ROOT / Path(value).expanduser()).resolve()


def experiment_path(name):
    name = safe_name(name, "experiment filename")
    path = EXPERIMENTS / name
    if not path.suffix:
        path = path.with_suffix(".yaml")
    if path.suffix not in (".yaml", ".yml") or not path.is_file():
        raise ValueError(f"Experiment YAML not found: {path}")
    return path


def native_flags(options, parser):
    actions = {action.dest: action for action in parser._actions if action.option_strings}
    flags = []
    for key, value in options.items():
        if key in MANAGED or key == "help":
            raise ValueError(f"{key} is managed by the experiment launcher")
        action = actions.get(key)
        option = "--" + key.replace("_", "-")
        if action is None or option not in action.option_strings:
            raise ValueError(f"Unknown native trainer option: {key}")
        if isinstance(action, argparse.BooleanOptionalAction):
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
            flags.append(option if value else "--no-" + option[2:])
        elif action.nargs == 0:
            if type(value) is not bool or action.const not in (True, False):
                raise ValueError(f"{key} must be a boolean flag")
            if value == action.const:
                flags.append(option)
            elif action.default != value:
                raise ValueError(f"{key} cannot be disabled by the native trainer")
        elif isinstance(action, argparse._AppendAction):
            entries = value if isinstance(value, list) else [value]
            flags.extend(f"{option}={scalar(entry)}" for entry in entries)
        elif action.nargs is None:
            flags.append(f"{option}={scalar(value)}")
        else:
            if not isinstance(value, list) or not value:
                raise ValueError(f"{key} requires a list of arguments")
            flags.extend([option, *(scalar(entry) for entry in value)])
    return flags


def scalar(value):
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if type(value) in (str, int, float):
        return str(value)
    raise ValueError(f"Expected a trainer argument value, got {value!r}")


def device_flags(runtime, kind):
    device = runtime.get("device", "gpu")
    if device == "gpu":
        family = runtime.get("family", "consumer")
        if family not in ("consumer", "a100", "a800", "h100", "auto"):
            raise ValueError("Unknown native GPU launcher family")
        gpus = runtime.get("gpus", 1)
        if type(gpus) is not int or gpus < 1:
            raise ValueError("runtime.gpus must be a positive integer")
        return ["gpu", family, kind, "--gpus", str(gpus)]
    if device == "cpu":
        threads = runtime.get("threads", 4)
        if type(threads) is not int or threads < 1:
            raise ValueError("runtime.threads must be a positive integer")
        return ["cpu", kind, "--threads", str(threads)]
    raise ValueError("runtime.device must be gpu or cpu")


def load_plan(path, suffix):
    from data.corpus_config import load_corpus_config
    from scripts.training_cli import base_parser, sft_parser

    spec = mapping(load_corpus_config(path.read_text(encoding="utf-8")), label="experiment",
                   allowed={"version", "name", "model", "tokenizer_dir", "expected_vocab_size",
                            "runtime", "checkpoint_root", "stages"})
    if type(spec.get("version")) is not int or spec["version"] != 1:
        raise ValueError("Expected experiment version 1")
    name = safe_name(spec.get("name", path.stem), "experiment name")
    model = mapping(spec.get("model", {}), label="model")
    runtime = mapping(spec.get("runtime", {}), label="runtime", allowed={"device", "family", "gpus", "threads"})
    stages = spec.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("Expected a nonempty stages list")
    plan, produced = [], {}
    ids = set()
    for raw in stages:
        stage = mapping(raw, label="stage", allowed={"id", "type", "data", "args", "init_from",
                                                    "checkpoint", "source", "output_dir", "adapter", "dataset"})
        stage_id = safe_name(stage["id"], "stage ID")
        if stage_id in ids:
            raise ValueError(f"Duplicate stage ID: {stage_id}")
        ids.add(stage_id)
        kind = stage["type"]
        if kind == "normalize":
            if stage.keys() - {"id", "type", "source", "output_dir", "adapter", "dataset"}:
                raise ValueError(f"Unexpected fields in normalize stage {stage_id}")
            from data.normalize import ADAPTERS

            output = relative_to_root(stage["output_dir"])
            source = relative_to_root(stage["source"])
            adapter = stage.get("adapter", "generic")
            dataset_name = stage["dataset"]
            if adapter not in ("generic", *ADAPTERS) or not isinstance(dataset_name, str) or not dataset_name.strip():
                raise ValueError(f"{stage_id} needs a valid adapter and dataset name")
            argv = [sys.executable, "-m", "data.normalize", str(source),
                    "--dataset", dataset_name, "--adapter", adapter,
                    "--output-dir", str(output), "--pipeline"]
            plan.append({"id": stage_id, "type": kind, "command": argv, "output": output,
                         "source": source, "adapter": adapter, "dataset_name": dataset_name})
            continue
        if kind not in FAMILIES:
            raise ValueError(f"Unsupported stage type: {kind!r}")
        if stage.keys() - {"id", "type", "data", "args", "init_from", "checkpoint"}:
            raise ValueError(f"Unexpected fields in {kind} stage {stage_id}")
        settings = mapping(stage.get("args", {}), label=f"{stage_id}.args")
        tag = f"{name}-{suffix}-{stage_id}"
        parent = None
        if kind == "base":
            if "init_from" in stage or "checkpoint" in stage:
                raise ValueError("BASE starts from random initialization")
            parser = base_parser()
            tokenizer = relative_to_root(spec["tokenizer_dir"])
            args = [f"--tokenizer-dir={tokenizer}"]
            data_flag = "dataset-path"
            settings = model | settings
        else:
            parser = sft_parser()
            data_flag = "sft-dataset-path"
            if ("init_from" in stage) == ("checkpoint" in stage):
                raise ValueError("SFT needs exactly one of init_from and checkpoint")
            if "init_from" in stage:
                parent = produced.get(stage["init_from"])
                if parent is None:
                    raise ValueError(f"SFT parent must be an earlier training stage: {stage['init_from']!r}")
            else:
                parent = dict(mapping(stage["checkpoint"], label="checkpoint", allowed={"source", "tag", "step"}))
                safe_name(parent["tag"], "checkpoint tag")
                if parent.get("step") is not None and (type(parent["step"]) is not int or parent["step"] < 1):
                    raise ValueError("checkpoint.step must be a positive integer")
            if parent["source"] not in FAMILIES:
                raise ValueError("SFT parent source must be base or sft")
            args = [f"--init-source={parent['source']}", f"--init-model-tag={parent['tag']}"]
        dataset = relative_to_root(stage["data"])
        args.extend([f"--{data_flag}={dataset}", f"--model-tag={tag}", *native_flags(settings, parser)])
        parsed = parser.parse_args(args)
        argv = [sys.executable, "-m", "scripts.run_training", *device_flags(runtime, kind), "--", *args]
        plan.append({"id": stage_id, "type": kind, "tag": tag, "command": argv,
                     "parent": parent, "dataset": dataset, "parsed": parsed})
        produced[stage_id] = {"tag": tag, "source": kind}
    if not produced:
        raise ValueError("The experiment must contain a training stage")
    root = relative_to_root(spec.get("checkpoint_root", os.getenv("NANOCHAT_BASE_DIR") or "outputs/experiments"))
    return spec, plan, root


def resolve_parent(root, reference):
    from nanochat.checkpoint_selection import resolve_checkpoint

    source = reference["source"]
    return resolve_checkpoint(root / FAMILIES[source], source=source, purpose="initialize",
                              model_tag=reference["tag"], step=reference.get("step"))


def check_vocab(spec, plan, *, dry_run=False):
    from nanochat.tokenizer import RustBPETokenizer
    from scripts.model_scale import preview_model

    for stage in plan:
        if stage["type"] != "base":
            continue
        directory = relative_to_root(spec["tokenizer_dir"])
        if directory.is_dir():
            size = RustBPETokenizer.from_directory(directory).get_vocab_size()
        elif dry_run and (size := spec.get("expected_vocab_size")) is not None:
            print(f"Tokenizer will be required at launch: {directory}", flush=True)
        else:
            raise FileNotFoundError(f"Native tokenizer directory not found: {directory}")
        if type(size) is not int or size < 1:
            raise ValueError("expected_vocab_size must be a positive integer")
        if size != spec.get("expected_vocab_size", size):
            raise ValueError(f"Expected tokenizer vocabulary {spec['expected_vocab_size']}, found {size}")
        args = stage["parsed"]
        model = preview_model(args, size, args.compute_dtype or "float32")
        print(f"{stage['id']}: {model.num_scaling_params()['total']:,} parameters, vocabulary {size:,}", flush=True)


def execute(spec, plan, checkpoint_root):
    from data.manifest import file_info
    from nanochat.dataset import get_parquet_paths

    check_vocab(spec, plan)
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(checkpoint_root))
    completed = {}
    for stage in plan:
        argv = list(stage["command"])
        if stage["type"] == "normalize":
            output = stage["output"]
            if (output / "parquet" / "manifest.json").is_file():
                receipt = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                if (receipt["dataset"] != stage["dataset_name"] or receipt["adapter"] != stage["adapter"]
                        or receipt["source"] != file_info(stage["source"])):
                    raise ValueError(f"Prepared dataset differs from the requested source or adapter: {output}")
                print(f"Reusing published Parquet: {output}", flush=True)
                continue
        else:
            for split in ("train", "val"):
                get_parquet_paths(split, stage["dataset"])
            if parent := stage["parent"]:
                selected = completed.get(parent["tag"]) or resolve_parent(checkpoint_root, parent)
                argv.extend([f"--model-step={selected.step}", f"--init-checkpoint-id={selected.checkpoint_id}"])
        print(shlex.join(argv), flush=True)
        subprocess.run(argv, cwd=ROOT, env=env, check=True)
        if stage["type"] in FAMILIES:
            selected = resolve_parent(checkpoint_root, {"source": stage["type"], "tag": stage["tag"]})
            completed[stage["tag"]] = selected
            print(f"{stage['id']}: final checkpoint {selected.directory} step {selected.step}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yaml_name", nargs="?", help="Filename under runs/experiments")
    parser.add_argument("--dry-run", action="store_true", help="Validate YAML and print commands without training")
    args = parser.parse_args()
    try:
        name = args.yaml_name or input("Experiment YAML filename: ").strip()
        path = experiment_path(name)
        spec, plan, root = load_plan(path, "preview" if args.dry_run else uuid4().hex[:10])
        if args.dry_run:
            check_vocab(spec, plan, dry_run=True)
            print(f"NANOCHAT_BASE_DIR={root}")
            for stage in plan:
                print(shlex.join(stage["command"]))
            return 0
        root.mkdir(parents=True, exist_ok=True)
        execute(spec, plan, root)
    except subprocess.CalledProcessError as exc:
        print(f"Experiment stopped after a failed stage (exit {exc.returncode}).", file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 128 - exc.returncode
    except (EOFError, KeyError, OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
