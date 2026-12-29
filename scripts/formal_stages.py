"""Run an explicitly selected window of the existing V2 text curriculum."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from eval.fixed_scoring import sha256_file
from nanochat.gpu_profiles.ampere_sm80 import DSA_BACKENDS, SM80_DEVICES
from nanochat.training_ops import admission
from nanochat.training_ops.formal_registry import FORMAL_ORDER
from nanochat.training_ops.formal_recipe import admit, compile_window, configure_base, slots
from nanochat.training_ops.formal_window import (
    DATA_STAGES, MODEL_STAGES, STAGES, TRAIN, Window, approved_source, candidate, export_candidate, read, select,
)
from nanochat.training_ops.runtime import read_config, validate_config
from nanochat.training_ops.window_budget import policy
from nanochat.training_routes.budgets import positive

DEVICES = ("cpu", "4060_ti", "3090", *SM80_DEVICES)

# Fixed local entry points only. No shell commands, network acquisition, or generated code.
ACTIONS = {
    "register": ("corpus_assets", "register"),
    "audit": ("training_quality",),
    "clean": ("clean_dialogues",),
    "classify": ("catalog_specialists",),
    "dedup": ("corpus_assets", "review"),
    "quality": ("training_quality",),
    "split": ("corpus_assets", "base"),
    "mixture": ("training_ops", "freeze"),
}


def configuration(args):
    config = read(args.config)
    expected = {"format", "template", "device", "run_dir", "data_root", "operations", "budget",
                "enabled", "actions", "native", "mid_budget", "sft_context", "conditional_embedding",
                "continual_config", "candidate_selection"}
    if config.get("format") not in ("formal-window-v1", "formal-window-v2") or config.keys() - expected:
        raise ValueError("Unsupported training window format or fields")
    selected = select(config["enabled"], start=args.start, end=args.end, only=args.only, skip=args.skip)
    if "infer" in selected:
        infer = config["actions"]["infer"]
        if "max_new_tokens" in infer:
            positive(infer["max_new_tokens"], "infer.max_new_tokens")
    if "evaluate" in selected:
        job = config["actions"]["evaluate"]
        # Pin the local suite before opening the window. The full plan is immutable on resume.
        digest = sha256_file(job["cases"])
        if job.get("cases_sha256") not in (None, digest):
            raise ValueError("Independent evaluation suite differs from the configured SHA256")
        job["cases_sha256"] = digest
    template = read(config["template"])
    if template.get("format") != "d32-window-v1" or type(template["indexer"]) is not bool:
        raise ValueError("Expected d32-window-v1 template with explicit indexer selection")
    cycle = read(template["cycle"])
    if isinstance(cycle["strict_policy"], str):
        cycle["strict_policy"] = read(cycle["strict_policy"])
    device = args.device or config["device"]
    if device not in template["devices"] or device not in DEVICES:
        raise ValueError(f"Unknown hardware template: {device}")
    previous = read(Path(config["run_dir"]) / "window-plan.json") if getattr(args, "resume", False) else None
    # Window.locked hashes the entire template, including unused devices. Preserve
    # the original shape for older windows without copying any saved settings.
    if previous is not None and device != "a100" and "a100" not in previous["template"]["devices"]:
        template["devices"].pop("a100", None)
    source = args.checkpoint or args.rollback
    if "base" in selected and source:
        raise ValueError("Fresh BASE cannot take another model. Use --resume or CPT.")
    if "base" not in selected and any(key not in DATA_STAGES for key in selected) and not source:
        raise ValueError("Supply --checkpoint or --rollback for this selection")
    if config.get("candidate_selection", "best") not in ("best", "promoted"):
        raise ValueError("Unknown candidate_selection")
    if config.get("actions", {}).keys() - set(DATA_STAGES + ("evaluate", "infer")):
        raise ValueError("Unknown or unsupported auxiliary action")
    if config.get("native", {}).keys() - (set(TRAIN) - {"base", "sft", "mid"}):
        raise ValueError("Unknown native slot")
    if type(config.get("conditional_embedding", False)) is not bool:
        raise ValueError("conditional_embedding must be boolean")
    if "mid" in selected:
        config["mid"] = read(cycle["mid_training"])
    operations = config["operations"]
    config.update(cycle=cycle, device=device, template=template, selected=selected,
                  operations=read_config(operations) if isinstance(operations, str) else validate_config(operations),
                  budget=policy(read(config["budget"])),
                  source=approved_source(source) if source else None, rollback=bool(args.rollback))
    if config["format"] == "formal-window-v2":
        production_selection(config)
    configure_base(config, getattr(args, "base_microbatch", None),
                   getattr(args, "full_sequence_backend", None), previous)
    return config


def production_selection(config):
    enabled = tuple(key for key in config["enabled"] if key in TRAIN)
    if enabled != FORMAL_ORDER:
        raise ValueError("A production window must register the nine stages in production order")
    selected = [key for key in config["selected"] if key in TRAIN]
    if not selected:
        return
    start = FORMAL_ORDER.index(selected[0])
    if selected != list(FORMAL_ORDER[start:start + len(selected)]):
        raise ValueError("A production segment cannot omit an intermediate stage")
    source = config["source"]
    if start and (not source or source.get("mode") not in (
            ("base", "indexer") if start == 1 else (FORMAL_ORDER[start - 1],))):
        raise ValueError(f"Production {selected[0]} requires promoted {FORMAL_ORDER[start - 1]}")
    native = config.get("native", {})
    missing = [f"native.{mode}" for mode in ("distill", "dpo") if mode in selected and not native.get(mode)]
    operations = config["operations"]
    if operations.get("experiment", {}).get("fixture"):
        raise ValueError("A production window requires a non-fixture experiment")
    for key in ("directory", "sha256"):
        if not operations.get("tokenizer", {}).get(key):
            missing.append(f"operations.tokenizer.{key}")
    if "sft" in selected and not operations.get("sft", {}).get("recipe"):
        missing.append("operations.sft.recipe")
    if missing:
        raise ValueError(f"Missing production asset bindings: {', '.join(missing)}")


def invoke(folder, module, argv, *, env=None, timeout=None):
    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        raise ValueError("Stage arguments must be a list of strings")
    with (folder / "stdout.txt").open("xb") as stdout, (folder / "stderr.txt").open("xb") as stderr:
        subprocess.run([sys.executable, "-m", "scripts." + module, *argv], check=True, env=env,
                       stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, timeout=timeout)


def sft_view(config, key, action, folder):
    from nanochat import local_recipe
    from nanochat.chat_protocol import render_supervised_conversation
    from scripts.sft_cycle import _load
    from scripts.chat_sft_core import ConversationPacker

    ops = config["operations"]
    tokenizer_stage = dict(args=[f"--vocab-size={config['template']['vocab_size']}"])
    tok = admission._tokenizer(ops, {"run_dir": config["run_dir"], "stages": [tokenizer_stage]}, None)
    binding = dict(tokenizer=ops["tokenizer"]["sha256"], vocab=tok.get_vocab_size())
    if key == "tokenizer":
        return binding
    recipe, _ = _load(ops["sft"]["recipe"])
    capacity = recipe["capacity"]
    train, _ = local_recipe.replay(recipe, tok, capacity)

    def render(row):
        if "agent_supervision" in row:
            from nanochat.training_ops.recipe_sources import render_agent
            ids, mask, regions, _ = render_agent(tok, row)
        else:
            ids, mask, regions = render_supervised_conversation(tok, row)
        if sum(mask[1:]) != row["supervised"]:
            raise ValueError(f"Supervision changed for {row['sample_id']}")
        return ids, mask, regions, 0

    batch_size = positive(action.get("batch_size", 1), "batch_size")
    packer = ConversationPacker(train, render, tok.get_bos_token_id(), capacity, batch_size,
                                buffer_size=positive(action.get("buffer_size", 100), "buffer_size"))
    target = folder / f"{key}.jsonl"
    with target.open("x", encoding="utf8") as stream:
        def emit(row):
            stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")

        if key == "encode":
            for row in train:
                ids, mask, regions, _ = render(row)
                emit(dict(sample_id=row["sample_id"], ids=ids, mask=mask, regions=regions))
        else:
            for batch in packer:
                emit(asdict(batch))
            if packer.rejected or packer.cropped_tokens or packer.emitted != len(train):
                raise ValueError("Finite SFT pack did not keep all supervised documents")
    return dict(binding, recipe=recipe["recipe_sha256"], records=len(train),
                path=str(target), sha256=sha256_file(target))


def _directory_binding(directory):
    # Bind every regular file, including files outside the published manifest.
    from nanochat.local_recipe import digest
    entries = {}

    def fail(error):
        raise error

    for root, dirs, files in os.walk(directory, onerror=fail):
        for name in dirs + files:
            item = Path(root) / name
            if item.is_symlink() or not (item.is_file() or item.is_dir()):
                raise ValueError(f"Unexpected stage output: {item}")
            entries[item.relative_to(directory).as_posix()] = None if item.is_dir() else sha256_file(item)
    if not any(entries.values()):
        raise ValueError("Empty stage output")
    return digest(entries)


def data_action(window, key):
    config = window.config
    action = config.get("actions", {}).get(key, {})
    result = window.completed(key)
    resuming = result is not None
    if result is None:
        folder = window.begin(key, key)
        if key in ACTIONS:
            module, *prefix = ACTIONS[key]
            args = action.get("args")
            if not isinstance(args, list) or not all(isinstance(a, str) for a in args) or "{output}" not in args:
                raise ValueError(f"actions.{key}.args must name a fresh {{output}}")
            output = folder / "product"
            refs = {"{output}": str(output), "{tokenizer}": config["operations"]["tokenizer"]["directory"]}
            for earlier in ACTIONS:
                if earlier in window.state["completed"]:
                    refs["{" + earlier + "}"] = window.completed(earlier)["path"]
            argv = [refs.get(a, a) for a in args]
            timeout = window.state["active"]["deadline"] - time.time()
            if timeout <= 0:
                raise TimeoutError("Data budget exhausted")
            invoke(folder, module, prefix + argv, timeout=timeout)
            if not output.exists() or output.is_symlink():
                raise ValueError(f"Stage {key} did not publish its output")
            result = dict(path=str(output))
            if output.is_file():
                result["sha256"] = sha256_file(output)
            elif output.is_dir():
                result["directory_sha256"] = _directory_binding(output)
                if (output / "manifest.json").is_file():
                    result["manifest_sha256"] = sha256_file(output / "manifest.json")
            else:
                raise ValueError("Invalid stage artifact type")
        else:
            result = sft_view(config, key, action, folder)
        window.finish(result)
    if "path" in result:
        path = Path(result["path"])
        if (not path.exists() or path.is_symlink() or
                (path.is_dir() and resuming and result.get("directory_sha256") != _directory_binding(path)) or
                (path.is_file() and result.get("sha256") != sha256_file(path)) or
                not (path.is_dir() or path.is_file()) or
                "manifest_sha256" in result and result["manifest_sha256"] != sha256_file(path / "manifest.json")):
            raise ValueError(f"Stage {key} artifacts changed")
        if key == "split":
            config["data_root"] = str(path)
        elif key == "mixture":
            config["operations"]["sft"] = {"recipe": str(path)}


def model_action(window, key, record, trained):
    from scripts.training_cycle import base_directory
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    config = window.config
    job = config.get("actions", {}).get(key, {})
    candidate(record)
    existing = window.completed(key)
    if existing:
        if existing["checkpoint_id"] != record["checkpoint_id"]:
            raise ValueError("Selected checkpoint changed across attempts")
        if key == "export":
            candidate(dict(record, dir=existing["path"]))
        elif "sha256" in existing and existing["sha256"] != sha256_file(Path(existing["path"])):
            raise ValueError(f"{key} artifact changed")
        return
    folder = window.begin(key, key)
    output = folder / "product"
    path = Path(record["dir"]).resolve()
    if path.parent.name != CHECKPOINT_FAMILIES[record["family"]]:
        raise ValueError("Expected a native V2 checkpoint directory")
    device = config["template"]["devices"][config["device"]]["device"]
    details = dict(checkpoint_id=record["checkpoint_id"])
    if key == "candidate":
        details.update(selection=record, rollback=config["rollback"], trained=trained)
    elif key == "export":
        export_candidate(record, output)
        details.update(path=str(output), kind="model_only")
    elif key == "quantize":
        import torch
        from nanochat.inference import load_inference_model
        with base_directory(path.parents[1]):
            model, _, meta = load_inference_model(record["family"], torch.device(device),
                                                   model_tag=path.name, step=record["step"],
                                                   resident_weights=False, packed_mx=True)
        if meta["checkpoint_id"] != record["checkpoint_id"] or not meta["inference_weights"].get("mx_packed_layers"):
            raise ValueError("Expected the selected MX-QAT checkpoint with packed FFN weights")
        with output.open("xb") as stream:
            torch.save(dict(format="nanochat-packed-mx-v1", source_id=record["checkpoint_id"],
                            model_config=meta["model_config"], tokenizer=meta["tokenizer"],
                            model_state_dict=model.state_dict()), stream)
        details.update(path=str(output), sha256=sha256_file(output), kind="packed_mx_state_dict")
    else:
        remaining = window.state["active"]["deadline"] - time.time()
        if remaining <= 0:
            raise TimeoutError("Evaluation time exhausted")
        start = time.monotonic()
        if key == "evaluate":
            invoke(folder, "capability_evaluation",
                   ["--config", job["config"], "--cases", job["cases"], "--cases-sha256", job["cases_sha256"],
                    "--stage", job["stage"], "--checkpoint-dir", str(path), "--step", str(record["step"]),
                    "--device", device, "--output", str(output)], timeout=remaining)
        else:
            output = folder / "stdout.txt"
            budget = ["--max-new-tokens", str(job["max_new_tokens"])] if "max_new_tokens" in job else []
            invoke(folder, "chat_cli", ["--source", record["family"], "--step", str(record["step"]),
                   "--model-tag", path.name, "--prompt", job["prompt"], "--device-type", device, "--json", *budget],
                   env=dict(os.environ, NANOCHAT_BASE_DIR=str(path.parents[1])), timeout=remaining)
        details.update(path=str(output), sha256=sha256_file(output), evaluation_latency=time.monotonic() - start)
    candidate(record)
    window.finish(details)


def run(config, resume, argv):
    from scripts.dense_budget import check_a800_window
    check_a800_window(config)
    from eval.promotion import GateRejected, evaluate_dev
    from scripts import training_cycle
    from scripts.stage_pipeline import run_pipeline
    from nanochat.training_ops.experiments import finish_reports
    admission.offline(config["operations"])
    window = Window(config["run_dir"], config, slots(config), resume)
    selected = config["selected"]
    with window.locked():
        for key in selected:
            if key in DATA_STAGES:
                data_action(window, key)
        trained = any(key in TRAIN for key in selected)
        record = config["source"]
        if trained:
            root = window.root / "cycle"
            pending = any(s.split("-")[0] in TRAIN for s in window.state["remaining"])
            journal_path = root / "run_manifest.json"
            complete = (journal_path.is_file() and read(journal_path)["status"] == "completed"
                        and (root / "training_candidates.json").is_file())
            if pending or not complete:
                window.begin("admission", "admission")
                spec = compile_window(window)
                report = admit(window, spec)
                window.finish({"plan_sha256": report["plan_sha256"]})
                training_cycle.run_cycle(spec, run_pipeline, evaluate_dev, GateRejected,
                                         admission=report, launch_args=argv, window=window)
                finish_reports(root, spec["training_ops"])
            else:
                from nanochat.cycle_manifest import CycleManifest
                journal = CycleManifest(root, root / "plan.json", training_cycle.publish)
                journal.verify_outputs(include_stages=True)
                for slot in window.slots:
                    if slot.split("-")[0] in TRAIN:
                        window.completed(slot)
            record = approved_source(root / (config.get("candidate_selection", "best") + ".json"))
            if record not in read(root / "training_candidates.json")["candidates"]:
                raise ValueError("Invalid selection outside the promoted pool")
        for key in selected:
            if key in MODEL_STAGES:
                model_action(window, key, record, trained)
    return window.file


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True, action="store_true", help="Explicitly execute the selected workflow")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--base-microbatch", type=int, help="A100/A800 BASE sequences per update microbatch")
    parser.add_argument("--full-sequence-backend", choices=DSA_BACKENDS,
                        help="A100/A800 DSA BASE only. New SDPA windows default to torch")
    parser.add_argument("--start", choices=STAGES)
    parser.add_argument("--end", choices=STAGES)
    parser.add_argument("--skip", choices=STAGES, action="append", default=[])
    parser.add_argument("--only", choices=STAGES)
    parent = parser.add_mutually_exclusive_group()
    parent.add_argument("--checkpoint", type=Path, help="V2 promoted decision or checkpoint metadata")
    parent.add_argument("--rollback", type=Path, help="Branch from a prior accepted candidate into a new window")
    args = parser.parse_args(argv)
    print(run(configuration(args), args.resume, argv))


if __name__ == "__main__":
    main()
