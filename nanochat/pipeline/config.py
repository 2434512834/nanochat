"""Configuration and typed artifact edges for single-host training pipelines."""

import re
from graphlib import TopologicalSorter
from pathlib import Path

from nanochat.fingerprints import require_sha256_fingerprint, stable_file_snapshot, strict_json_loads


MODULES = {
    "tokenizer_import": "scripts.pipeline.import_tokenizer",
    "tokenizer": "scripts.tokenizer.tok_train",
    "data_audit": "scripts.evaluation.pretrain_data_audit",
    "base": "scripts.base.base_train",
    "mid": "scripts.mid.mid_train",
    "sft": "scripts.sft.chat_sft",
    "sft_audit": "scripts.evaluation.sft_audit",
    "dpo": "scripts.preference.chat_dpo",
    "rm": "scripts.preference.chat_rm",
    "prm": "scripts.prm.chat_prm",
    "rlvr": "scripts.rl.chat_rl",
    "distill": "scripts.data.distill_verified",
    "evaluation": "scripts.evaluation.chat_eval",
    "base_evaluation": "scripts.evaluation.base_eval",
    "compare": "scripts.self_improvement.experiments",
    "native_export": "scripts.checkpoint.native_package",
    "native_validate": "scripts.checkpoint.native_package",
}
MODULE_ACTIONS = {"compare": "compare", "native_export": "export", "native_validate": "validate"}
RESUMABLE = {"base", "mid", "sft", "dpo", "rm", "prm", "rlvr"}
RESUME_OPTIONS = {
    "base": {"--resume-from-step", "--resume-latest", "--resume-best"},
    "rm": {"--resume", "--resume-from"},
    "prm": {"--resume", "--resume-from"},
}
SOURCE_ROOT = Path(__file__).resolve().parents[2]


def name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError(f"invalid pipeline identifier {value!r}")
    return value


def object_fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() <= set(required) | set(optional):
        raise ValueError(f"expected object with fields {sorted(required)} and optional {sorted(optional)}")
    return value


def argv(value):
    if not isinstance(value, list) or any(not isinstance(arg, str) or not arg or "\0" in arg for arg in value):
        raise ValueError("stage arguments must be a JSON array of non-empty strings")
    return value


def output_path(value):
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError(f"invalid relative artifact path {value!r}")
    path = Path(value)
    if path.is_absolute() or len(path.parts) < 2 or ".." in path.parts or path.parts[0] != "work":
        raise ValueError(f"artifact path must be inside work/: {value!r}")
    return path


def external_path(value):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("external artifacts and run root require absolute paths")
    path = Path(value)
    if path.resolve().is_relative_to(SOURCE_ROOT):
        raise ValueError(f"external path is inside the source tree: {path}")
    return path


def load(path):
    data, _ = stable_file_snapshot(path)
    return validate(strict_json_loads(data, source=path))


def validate(config):
    object_fields(config, {"schema", "stages"})
    if config["schema"] != "nanochat.pipeline.v1":
        raise ValueError("unsupported pipeline schema")
    stages = config["stages"]
    if not isinstance(stages, dict) or not stages:
        raise ValueError("stages must be a non-empty object")
    for stage in stages.values():
        object_fields(stage, {"type", "args", "inputs", "outputs"}, {"resume_args"})
        if not isinstance(stage["inputs"], dict) or not isinstance(stage["outputs"], dict) or not stage["outputs"]:
            raise ValueError("inputs must be an object and outputs a non-empty object")
    graph, produced = {}, set()
    for stage_id, stage in stages.items():
        name(stage_id)
        kind = stage["type"]
        if not isinstance(kind, str) or kind not in MODULES:
            raise ValueError(f"{stage_id}: unsupported stage type")
        argv(stage["args"])
        if kind in MODULE_ACTIONS and stage["args"][:1] != [MODULE_ACTIONS[kind]]:
            raise ValueError(f"{stage_id}: expected {MODULE_ACTIONS[kind]} operation")
        if "resume_args" in stage:
            if kind not in RESUMABLE or not argv(stage["resume_args"]):
                raise ValueError(f"{stage_id}: native resume arguments are unsupported or empty")
            options = RESUME_OPTIONS.get(kind, {"--resume"})
            selector = [arg.partition("=")[0] for arg in stage["resume_args"]
                        if arg.partition("=")[0] in options]
            if len(selector) != 1:
                raise ValueError(f"{stage_id}: resume_args requires exactly one native resume selector")
        inputs, outputs = stage["inputs"], stage["outputs"]
        for role, value in outputs.items():
            name(role)
            path = output_path(value)
            if path in produced:
                raise ValueError(f"multiple producers of {path}")
            produced.add(path)
        dependencies = set()
        for role, spec in inputs.items():
            name(role)
            if isinstance(spec, str):
                producer, sep, artifact = spec.partition(".")
                if not sep or producer not in stages or artifact not in stages[producer].get("outputs", {}):
                    raise ValueError(f"{stage_id}: unknown artifact {spec}")
                dependencies.add(producer)
            else:
                object_fields(spec, {"path", "sha256"})
                external_path(spec["path"])
                require_sha256_fingerprint(spec["sha256"], f"{stage_id}.{role}")
        for arg in stage["args"] + stage.get("resume_args", []):
            if arg.startswith(("@input:", "@input_dir:", "@output:", "@output_dir:")):
                prefix, role = arg[1:].split(":", 1)
                if role not in (outputs if prefix.startswith("output") else inputs):
                    raise ValueError(f"{stage_id}: unknown argument reference {arg}")
        graph[stage_id] = sorted(dependencies)
    for path in produced:
        for parent in path.parents:
            if parent in produced:
                raise ValueError(f"artifact paths overlap: {parent} and {path}")
    return config, list(TopologicalSorter(graph).static_order())
