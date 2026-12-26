"""Compile Agent recipes to the native, resumable stage pipeline."""
import hashlib
import json
from pathlib import Path
import sys

from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.pipeline_audit import audit_stage_splits, stage_sources


TRAINING = {
    "general_sft": ("distill", None), "agent_sft": ("distill", "sft"),
    "agent_kd": ("distill", "kd"), "agent_dpo": ("dpo", "dpo"),
    "agent_rlvr": ("rlvr", "agent"), "mixed_alignment": ("distill", "sft"),
}
STAGES = ("base", *TRAINING, "agent_evaluation", "general_evaluation")


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def fingerprint(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def initial_model(options, order):
    from nanochat.checkpoint_manager import (_load_bound_tokenizer, _read_metadata,
                                             _verify_bound_tokenizer_snapshot)
    if "base" in order:
        from nanochat.tokenizer import RustBPETokenizer
        if not options.base_stage or options.source_dir or options.source_step is not None:
            raise ValueError("BASE needs --base-stage instead of a checkpoint source")
        base = parse_training_row(options.base_stage.read_bytes())
        root = Path(base["base_dir"]).resolve()
        tag, steps = base["tag"], base["steps"]
        if (not tag or Path(tag).name != tag or tag in (".", "..") or type(steps) is not int or steps < 1
                or not isinstance(base["args"], list) or not all(isinstance(a, str) for a in base["args"])):
            raise ValueError("Invalid BASE tag, steps or arguments")
        flags = {a.split("=", 1)[0] for a in base["args"]}
        if flags & {"--resume-from-step", "--model-tag", "--num-iterations"} or "--dataset-path" not in flags:
            raise ValueError("BASE needs a local --dataset-path and managed step, resume and tag")
        tokenizer = RustBPETokenizer.from_directory(root / "tokenizer")
        return dict(dir=str(root/"base_checkpoints"/tag), step=steps), tokenizer, base
    if options.source_dir is None or options.source_step is None or options.source_step < 0 or options.base_stage:
        raise ValueError("Choose --source-dir and --source-step or select BASE")
    directory, step = options.source_dir.resolve(), options.source_step
    metadata = _read_metadata(directory, step)
    snapshot, versions = _verify_bound_tokenizer_snapshot(directory, step, metadata["tokenizer"])
    config = metadata["model_config"]
    tokenizer = _load_bound_tokenizer(directory, step, snapshot, versions, expected_vocab_size=config["vocab_size"])
    return dict(dir=str(directory), step=step, checkpoint_id=metadata["checkpoint_id"]), tokenizer, None


def inspect_view(path, mode, tok, limit, expected, validation):
    samples = tokens = longest = 0
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            sha.update(line)
            if not line.strip():
                continue
            try:
                row = parse_training_row(line)
                if row.get("split") == "test":
                    raise ValueError("Test split is frozen")
                for example in encode_row(row, mode, tok, limit, validation=validation):
                    samples += 1
                    tokens += sum(t != -100 for _, labels in example for t in labels)
                    longest = max(longest, *(len(x) for x, _ in example))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not samples or sha.hexdigest() != expected:
        raise ValueError(f"Empty or changed stage input {path}")
    return dict(path=str(path), samples=samples, sha256=expected, max_input_tokens=longest,
                reference_tokens=tokens)


def compile_plan(options):
    config = parse_training_row(options.config.read_bytes())
    if config.get("version") != 1:
        raise ValueError("Expected an Agent pipeline version 1 recipe")
    order = options.stages or config["stages"]
    if (not order or len(order) != len(set(order)) or set(order) - set(STAGES)
            or order != sorted(order, key=STAGES.index)):
        raise ValueError(f"Select distinct stages in order {STAGES}")
    profile = options.profile or config["profile"]
    resource = config["resources"][profile]
    seed = config["seed"]
    device = resource["device"]
    limit = resource["sequence_length"]
    accumulation = resource["batch_size"] * resource["gradient_accumulation"]
    if not all(type(v) is int and v >= 1 for v in (resource["batch_size"], resource["gradient_accumulation"], limit)):
        raise ValueError("Invalid batch, accumulation or sequence length")
    source, tok, base = initial_model(options, order)
    if base is None and any(k in TRAINING for k in order):
        from nanochat.checkpoint_manager import _read_metadata
        meta = _read_metadata(Path(source["dir"]), source["step"])
        if limit > meta["model_config"]["sequence_len"]:
            raise ValueError("Profile exceeds the selected model context. Set sequence_length explicitly.")
    root = options.output_dir.resolve()
    dataset = options.data.resolve()
    needs_agent = any(k.startswith("agent_") or k == "mixed_alignment" for k in order)
    raw = (dataset/"manifest.json").read_bytes() if needs_agent else None
    manifest = parse_training_row(raw) if needs_agent else {}
    manifest_sha = hashlib.sha256(raw).hexdigest() if raw else None
    if needs_agent and manifest.get("format") != "agent-zh-v2":
        raise ValueError("Expected an agent-zh-v2 manifest")
    if options.manifest_sha256 and manifest_sha != options.manifest_sha256:
        raise ValueError("Agent manifest fingerprint changed")
    kd_manifest = None
    if options.kd_data:
        if "agent_kd" not in order:
            raise ValueError("--kd-data requires the agent_kd stage")
        kd_manifest = parse_training_row((options.kd_data/"manifest.json").read_bytes())
        if (kd_manifest.get("format") != "agent-local-kd-v2" or kd_manifest.get("ready") is not True
                or kd_manifest["source_sha256"] != manifest_sha):
            raise ValueError("Local KD pack is empty or derived from another Agent dataset")
    if any(k in order for k in ("general_sft", "mixed_alignment")):
        if not options.general_train or not options.general_dev:
            raise ValueError("General SFT and mixed alignment need --general-train and --general-dev")
    extras = {}
    stages = []
    previous = source
    for name in order:
        if name not in TRAINING:
            continue
        mode, view = TRAINING[name]
        settings = config["training"][name]
        steps = settings["steps"]
        if type(steps) is not int or steps < 1:
            raise ValueError("Invalid optimizer step budget")
        folder = options.kd_data.resolve() if name == "agent_kd" and kd_manifest else dataset
        train = folder/view/"train.jsonl" if view else options.general_train.resolve()
        val = folder/view/"dev.jsonl" if view else options.general_dev.resolve()
        args = [f"--train={train}", f"--validation={val}", "--agent-audit", "--data-guard=reject",
                f"--agent-delta-samples={resource.get('delta_samples', 0)}",
                "--cuda-graph=off", "--attention-backend=sdpa", f"--device={device}",
                f"--compute-dtype={resource['precision']}", f"--max-seq-len={limit}",
                f"--accumulation-steps={accumulation}", f"--seed={seed}", f"--lr={settings['lr']}",
                f"--example-storage={config['storage']}", f"--save-every={min(config['save_every'], steps)}",
                f"--recompute={resource['gradient_checkpointing']}"]
        if mode == "rlvr":
            args.extend(["--require-agent-steps", "--verifier=mixed"])
            for key in ("reply_budget", "episode_budget", "group_size", "rollout_workers",
                        "max_tool_calls", "max_steps", "max_retries", "prefetch_groups"):
                args.append(f"--{key.replace('_', '-')}={resource[key]}")
            for key in ("temperature", "kl_coef", "kl_target", "dynamic_retries"):
                args.append(f"--{key.replace('_', '-')}={settings[key]}")
            args.append("--agent-reward-config="+json.dumps(settings["reward_config"], sort_keys=True))
        if mode == "dpo":
            args.extend(["--skip-prompt-logits", f"--beta={settings['beta']}"])
        if settings.get("curriculum"):
            from nanochat.training_routes.agent_curriculum import read_curriculum
            path = Path(settings["curriculum"]).resolve()
            read_curriculum(path, steps, mode)
            frozen = root / f"{name}_curriculum.json"
            extras[frozen] = path.read_bytes()
            args.append(f"--agent-curriculum={frozen}")
        if name == "mixed_alignment":
            weights = settings["token_weights"]
            sources = {"general": options.general_train.resolve()}
            for source_name, path in options.general_task or ():
                if source_name in sources or source_name in {"train", "validation", "schedule"}:
                    raise ValueError("Ambiguous general task name")
                sources[source_name] = Path(path).resolve()
            if set(weights) != {"train", *sources}:
                raise ValueError("token_weights must contain train (agent) and all general sources")
            from nanochat.training_routes.fairness import checked_weight_total
            checked_weight_total(list(weights.values()))
            if not all(weights.values()):
                raise ValueError("Remove disabled sources from the mixture")
            for split, path in sources.items():
                args.extend(["--task", split, str(path)])
            schedule = root / "mixed_schedule.json"
            extras[schedule] = encode_json([dict(start_step=1, weights=weights)])
            args.extend([f"--sampling-schedule={schedule}", "--agent-token-mixture"])
        output = root/name
        if output == Path(source["dir"]):
            raise ValueError("Stage may not replace the source model")
        stages.append(dict(name=name, mode=mode, steps=steps, output_dir=str(output), args=args,
                           gates=[dict(split="validation", **settings["gate"])]))
        previous = dict(dir=str(output), step=steps)
    identities = audit_stage_splits(stages)
    preview = []
    if base:
        preview.append(dict(name="base", output=source, training=base))
    for stage in stages:
        name, mode = stage["name"], stage["mode"]
        inputs = {}
        hashes = {k: v[1] for k, v in identities[name].items()}
        for split, file, validation in stage_sources(stage):
            path = Path(file)
            if TRAINING[name][1] and split in ("train", "validation"):
                pinned = kd_manifest if name == "agent_kd" and kd_manifest else manifest
                key = f"{TRAINING[name][1]}/{path.name}"
                if hashes[split] != pinned["files"][key]:
                    raise ValueError(f"Unpinned or modified Agent view {path}")
            inputs[split] = inspect_view(path, mode, tok, limit, hashes[split], validation)
        stage["expected_data_sha256"] = hashes.copy()
        if name == "mixed_alignment":
            hashes["schedule"] = hashlib.sha256(extras[schedule]).hexdigest()
        stage["args"].append("--agent-input-hashes="+json.dumps(hashes, sort_keys=True))
        draws = stage["steps"] * accumulation
        if mode == "rlvr":
            estimate = dict(effective_tokens=None, max_generated_tokens=draws*resource["group_size"]
                            *resource["episode_budget"]*(1+config["training"][name]["dynamic_retries"]))
        else:
            average = {k: v["reference_tokens"]/v["samples"] for k, v in inputs.items() if k != "validation"}
            expected = average["train"]
            if name == "mixed_alignment":
                expected = sum(weights.values())/sum(weights[k]/avg for k, avg in average.items())
            estimate = dict(estimated_supervised_tokens=round(expected*draws))
        preview.append(dict(stage, inputs=inputs, **estimate))
    evaluations = []
    common = ["--source-dir", previous["dir"], "--source-step", str(previous["step"]), "--device", device]
    if "agent_evaluation" in order:
        suite = dataset/"agent/dev.jsonl"
        sha = manifest["files"]["agent/dev.jsonl"]
        if fingerprint(suite) != sha:
            raise ValueError("Agent development set has changed")
        evaluations.append([sys.executable, "-m", "scripts.agent_eval", str(suite), "--mode", "model",
                            "--sha256", sha, "--report", str(root/"agent_dev.json"), "--seed", str(seed),
                            "--reply-budget", str(resource["reply_budget"]), "--episode-budget",
                            str(resource["episode_budget"]), *common])
    if "general_evaluation" in order:
        if not options.general_suite:
            raise ValueError("Ordinary Chinese evaluation needs --general-suite")
        general = [sys.executable, "-m", "scripts.zh_eval", "--suite", str(options.general_suite.resolve()),
                   "--suite-sha256", fingerprint(options.general_suite), "--device-type", device, "--seed", str(seed),
                   "--attention-backend", "sdpa"]
        if stages:
            evaluations.append([*general, "--checkpoint-dir", source["dir"], "--step", str(source["step"]),
                                "--output", str(root/"general_before.json")])
        evaluations.append([*general, "--checkpoint-dir", previous["dir"], "--step", str(previous["step"]),
                            "--output", str(root/"general.json"),
                            *(["--compare-with", str(root/"general_before.json")] if stages else [])])
    if needs_agent and fingerprint(dataset/"manifest.json") != manifest_sha:
        raise ValueError("Dataset manifest changed during planning")
    plan = dict(version=1, source=source, profile="formal", stages=stages)
    return (plan, extras, dict(order=order, source=source, resources=resource, profile=profile,
                              stages=preview, evaluations=evaluations, base=base, data_integrity="sha256",
                              manifest_sha256=manifest_sha, local_kd=kd_manifest))
