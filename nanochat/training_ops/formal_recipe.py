"""Compile the selected portion of a D32 profile into a managed training_cycle V2 plan."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from nanochat.gpu_profiles.ampere_sm80 import DEFAULT_DSA_BACKEND, SM80_DEVICES
from nanochat.local_recipe import digest
from nanochat.training_ops import admission
from nanochat.training_ops.formal_registry import REGISTRY, canonical, option_values, require_parent, validate_native_identity
from nanochat.training_ops.formal_window import TRAIN, candidate, read, select
from nanochat.training_ops.window_budget import ledger_limits
from nanochat.training_routes import session_audit
from nanochat.training_routes.budgets import _replace, integer, positive, compile_budgets
from nanochat.gpu_profiles.execution_mode import keep_plan_execution


def _set_stage_runtime(stage, options):
    has_mode = bool(option_values(stage["args"], "--execution-mode")) or "execution-mode" in options
    for flag, value in options.items():
        if flag != "cuda-graph" or not has_mode:
            _replace(stage, flag, value)
    keep_plan_execution(stage["args"], legacy_default=False)


def slots(config):
    result = []
    for key in config["selected"]:
        if key == "mid":
            result.extend("mid-" + item["name"] for item in config["mid"]["stages"])
        else:
            result.append(key)
        if key == "base" and config["template"]["indexer"]:
            result.append("base-indexer")
    return result


def validate_order(spec):
    stages = spec["stages"]
    formal = spec["formal_window"]
    if not stages or stages[0]["mode"] != "tokenizer" or "training_ops" not in spec:
        raise ValueError("A formal window must load a local tokenizer under managed controls")
    if bool(formal["source"]) == ("base" in formal["selected"]):
        raise ValueError("Select BASE for a fresh model or supply a previously promoted checkpoint")
    if any(key not in TRAIN for key in formal["selected"]) or select(formal["selected"]) != formal["selected"]:
        raise ValueError("Formal selection does not follow the registered stage order")
    seen = []
    for item in stages[1:]:
        key = item["window_stage"]
        expected = "indexer" if item["window_slot"] == "base-indexer" else TRAIN[key]
        if (item["mode"] != expected or item.get("optional") or item.get("processes", 1) != 1
                or key not in formal["selected"] or expected not in ("base", "indexer", "sft") and not item.get("gates")):
            raise ValueError(f"Invalid formal binding for {key}")
        if "stage_contract" in item and (canonical(key) not in REGISTRY or item["window_slot"] != key
                                         or item["stage_contract"] != REGISTRY[canonical(key)].identity()):
            raise ValueError(f"Invalid registered identity for {key}")
        seen.append(item["window_slot"])
    expected = formal["slots"]
    if "mid_training" in spec and not any(s.startswith("mid-") for s in seen):
        expected = [k for k in expected if not k.startswith("mid-")]
    if seen != expected:
        raise ValueError("Missing, duplicate or unordered formal training stage")


def _parent_inputs(record, spec):
    """Retain prior exclusions whenever a selected segment inherits weights."""
    from eval.strict import check_inventory
    root = Path(record["dir"]).resolve().parents[1]
    previous = read(root / "plan.json")
    pool = read(root / "training_candidates.json")
    if (record not in pool["candidates"] or pool["policy"] != spec["strict_policy"]
            or pool.get("session_isolation") != spec.get("session_isolation")
            or previous["evaluations"] != spec["evaluations"]):
        raise ValueError("Source candidate needs the same completed protocol and development gates")
    inventory = root / "training.sha256"
    if check_inventory(inventory) != pool["inventory_digest"]:
        raise ValueError("Parent inventory changed")
    return dict(path=str(inventory), sha256=pool["inventory_digest"], probes=pool["training_probes"])


def _base_stage(config):
    base = deepcopy(next(s for s in config["cycle"]["stages"] if s["mode"] == "base"))
    for flag, value in config["template"]["base_options"].items():
        _replace(base, flag, value)
    return base


def configure_base(config, microbatch, backend, previous):
    """Freeze BASE-only choices before the window identity is computed."""
    from scripts.training_cli import base_parser
    if config["device"] not in SM80_DEVICES or "base" not in config["selected"]:
        if microbatch is not None or backend is not None:
            raise ValueError("BASE overrides require an A100/A800 window including BASE")
        return
    if microbatch is not None:
        config["base_microbatch"] = positive(microbatch, "base_microbatch")
    args = base_parser().parse_args(_base_stage(config)["args"])
    if args.attention != "dsa":
        if backend is not None:
            raise ValueError("--full-sequence-backend requires DSA with SDPA")
        return
    if backend is not None:
        config["full_sequence_backend"] = backend
    elif args.full_sequence_backend is None and (previous is None or "full_sequence_backend" in previous):
        config["full_sequence_backend"] = DEFAULT_DSA_BACKEND


def compile_window(window):
    from scripts.training_cli import base_parser
    from scripts import mid_train, sft_cycle, training_cycle
    from nanochat.training_config import accumulation_plan
    config = window.config
    template = config["template"]
    cycle = config["cycle"]
    profile = template["devices"][config["device"]]
    device, dtype = profile["device"], profile["precision"]
    selected = config["selected"]
    if cycle["version"] != 2 or cycle["stages"][0]["mode"] != "tokenizer":
        raise ValueError("Expected a V2 recipe")
    defaults = {s["mode"]: deepcopy(s) for s in cycle["stages"] if s["mode"] != "base"}
    tokenizer = defaults["tokenizer"]
    _replace(tokenizer, "vocab-size", template["vocab_size"])
    base = _base_stage(config)
    micro = config.get("base_microbatch", profile["micro_batch"])
    _replace(base, "device-batch-size", micro)
    if "full_sequence_backend" in config:
        _replace(base, "full-sequence-backend", config["full_sequence_backend"])
    base, = compile_budgets([base], {"base": {"input_tokens": template["base_input_tokens"]}})
    context = integer(base, "max-seq-len")
    batch = integer(base, "total-batch-size")
    _, _, accum = accumulation_plan(batch, profile["micro_batch"], context, 1)
    if accum != positive(profile["gradient_accumulation"], "gradient_accumulation"):
        raise ValueError("Global batch disagrees with micro batch, sequence length or accumulation")
    if micro != profile["micro_batch"]:
        accumulation_plan(batch, micro, context, 1)
    attention = base_parser().parse_args(base["args"]).attention
    backend = "sdpa" if attention == "dsa" else profile["attention_backend"]
    common = {"compute-dtype": dtype, "attention-backend": backend, "cuda-graph": "off"}
    _set_stage_runtime(base, {**common, "device-type": device})
    source = config["source"]
    if source:
        from nanochat.checkpoint_manager import model_config_from_checkpoint
        model = model_config_from_checkpoint(candidate(source))
        context = model.sequence_len
    formal = dict(base_template=deepcopy(base), source=source, context=context,
                  selected=[k for k in selected if k in TRAIN],
                  slots=[k for k in window.slots if k.split("-")[0] in TRAIN])
    if config["format"] == "formal-window-v2":
        formal["strict_data_isolation"] = True
    plan = window.root / "cycle" / "plan.json"
    legacy = (window.resume and plan.is_file() and
              not any("stage_contract" in stage for stage in read(plan)["stages"]))
    operations = deepcopy(config["operations"])
    if "training_budget" in operations:
        raise ValueError("Use a single training window budget for all stages")
    operations["training_budget"] = ledger_limits(window.budget, window.state["started"])
    checkpoint = operations.setdefault("checkpoint", {})
    checkpoint["reserve_bytes"] = max(checkpoint.get("reserve_bytes", 0), window.budget.get("reserve_disk_bytes") or 0)
    spec = dict(version=2, run_dir=str(window.root / "cycle"), stages=[tokenizer],
                strict_policy=cycle["strict_policy"], training_ops=operations, formal_window=formal,
                evaluations=[dict(gate, device=device) for gate in cycle["evaluations"]])
    session_audit.configure(spec)
    if source:
        formal["parent_inputs"] = _parent_inputs(source, spec)
    if config.get("continual_config"):
        spec["continual_config"] = config["continual_config"]
    native = {**common, "device": device}
    for key in formal["selected"]:
        mode = TRAIN[key]
        if key == "mid":
            if context != formal["context"]:
                formal["mid_input_context"] = context
            mid = deepcopy(config["mid"])
            admission.bind_mid_sources(mid, operations.get("data_sources", {}))
            mid = mid_train.apply_budget(mid, read(config["mid_budget"]))
            mid["processes"] = 1
            runtime = {"args": mid.get("runtime_args", [])}
            _set_stage_runtime(runtime, native)
            mid["runtime_args"] = runtime["args"]
            mid_train.require_budget(dict(stages=[base], mid_training=mid))
            context = mid_train.check_context(mid, context)
            spec["mid_training"] = mid
            continue
        if key == "base":
            stage = base
        elif key == "sft":
            stage = defaults["sft"]
            length = config.get("sft_context") or context
            _set_stage_runtime(stage, {**common, **template["sft_options"], "device-type": device,
                                       "max-seq-len": length, "device-batch-size": profile["micro_batch"]})
            recipe = operations.get("sft", {}).get("recipe")
            if recipe:
                sft_cycle.bind(stage, recipe, conditional_embedding=config.get("conditional_embedding", False))
            elif (source and not formal.get("strict_data_isolation")) or config.get("conditional_embedding"):
                raise ValueError("SFT after an imported parent or with controls requires a frozen local recipe")
        else:
            stage = deepcopy(config.get("native", {}).get(key, defaults.get(mode)))
            fields = {"name", "mode", "steps", "args", "gates", "processes", "qwen4_teacher"}
            if key == "cold_start":
                fields.add("require_all_skills")
            if not stage or stage.get("mode", mode) != mode or set(stage) - fields:
                raise ValueError(f"Provide V2 arguments, steps and validation gates under native.{key}")
            if stage.get("processes", 1) != 1:
                raise ValueError("Formal windows are single device")
            stage.update(mode=mode, name=key)
            flags = {s.partition("=")[0] for s in stage["args"]}
            if key in ("agent_sft", "specialist_sft") and flags & {
                    "--teacher-dir", "--teacher-step", "--extra-teacher", "--on-policy-fraction"}:
                raise ValueError("Use the distill slot for teacher objectives")
            if key == "agent_sft" and "--agent-audit" not in flags:
                stage["args"].append("--agent-audit")
            if key == "preference":
                choices = [arg for arg in stage["args"] if arg.partition("=")[0] == "--preference"]
                if len(choices) != 1 or choices[0] not in {
                        "--preference=ipo", "--preference=simpo", "--preference=kto", "--preference=orpo"}:
                    raise ValueError("Preference requires an explicit IPO, SimPO, KTO or ORPO objective")
            if key == "dpo" and "--preference" in flags:
                raise ValueError("The DPO slot uses the native DPO objective")
            _set_stage_runtime(stage, native)
        identity = canonical(key)
        if identity in REGISTRY:
            if not legacy:
                stage["stage_contract"] = REGISTRY[identity].identity()
            validate_native_identity(identity, stage["args"], production=True)
        if source and len(spec["stages"]) == 1 and identity in REGISTRY:
            require_parent(identity, source)
        if key == "context":
            target = integer(stage, "extend-context-to")
            if target <= context:
                raise ValueError("Context Extension must grow the parent context")
            context = target
        if integer(stage, "max-seq-len", context) > context:
            raise ValueError(f"{key} exceeds parent context")
        stage.update(window_stage=key, window_slot=key, processes=1)
        spec["stages"].append(stage)
        if key == "base" and template["indexer"]:
            indexer = defaults["indexer"]
            indexer.update(window_stage=key, window_slot="base-indexer", device=device, compute_dtype=dtype)
            spec["stages"].append(indexer)
    available = {TRAIN[k] for k in formal["selected"]} | {s["mode"] for s in spec["stages"]}
    rules = {k: v for k, v in cycle["stage_promotion"].items() if k in available}
    if rules:
        spec["stage_promotion"] = rules
    training_cycle.validate(spec)
    return spec


def check_device(name, profile):
    import os
    from scripts.launch_text import choose_device
    if int(os.getenv("WORLD_SIZE", "1")) != 1 or "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        raise ValueError("Launch one standalone process")
    if profile["device"] == "cuda":
        import torch
        gpu = "4060" if name == "4060_ti" else name
        choose_device("rtx" if gpu == "4060" else gpu, gpu, live=True)
        if name == "4060_ti" and "4060 ti" not in torch.cuda.get_device_name(0).lower():
            raise ValueError("Expected an RTX 4060 Ti")
    elif profile["device"] != "cpu" or name != "cpu":
        raise ValueError("Unknown device binding")


def admit(window, spec):
    """Use the existing live checks on just the selected data and stage shapes."""
    from scripts import launch_text, sft_cycle, mid_train
    from scripts.prepare_exact_view import prepare_exact_view
    from scripts.text_inventory import bind_view
    from scripts.training_cli import base_parser, validate_base_lr
    from scripts.model_scale import preview_model
    from nanochat.training_ops.resources import resource_preflight
    from nanochat.checkpoint_manager import model_config_from_checkpoint
    config = window.config
    profile = config["template"]["devices"][config["device"]]
    check_device(config["device"], profile)
    ops = spec["training_ops"]
    formal = spec["formal_window"]
    source = formal["source"]
    base = formal["base_template"]
    args = base_parser().parse_args([*base["args"], f"--num-iterations={base['steps']}"])
    stage = next((s for s in spec["stages"] if s["mode"] == "sft"), None)
    recipe = sft_cycle.validate(stage) if stage and "local_recipe" in stage else None
    tok = admission._tokenizer(ops, spec, recipe)
    if not source:
        validate_base_lr(args, base["steps"], [args.embedding_lr, args.unembedding_lr, args.matrix_lr, args.scalar_lr])
        model = preview_model(args, tok.get_vocab_size(), args.compute_dtype).config
    else:
        meta = candidate(source)
        if formal.get("strict_data_isolation"):
            from nanochat.training_routes.data_exposure import checkpoint_history, require_strict_history

            require_strict_history(checkpoint_history(meta))
        if meta["tokenizer"]["sha256"] != ops["tokenizer"]["sha256"]:
            raise ValueError("Imported model and tokenizer differ")
        model = model_config_from_checkpoint(meta)
        args.max_seq_len = model.sequence_len
    cases = launch_text.check_inputs(spec, check_parquet=False)
    if not source:
        view, manifest = prepare_exact_view(Path(config["data_root"]), window.root / "views", cases,
                                            base_only=not stage or recipe is not None)
        bind_view(spec, view, manifest)
    if formal.get("strict_data_isolation"):
        _bind_isolation(spec, config["data_root"])
    if "parquet_view" in spec and session_audit.enabled(spec):
        launch_text.check_inputs(spec, check_parquet=False)
    root = Path(spec["run_dir"])
    context = mid_train.check_context(spec.get("mid_training", {"stages": []}),
                                     formal.get("mid_input_context", args.max_seq_len))
    context = max(context, *(integer(item, "extend-context-to", 0) for item in spec["stages"]))
    limits = dict(ops.get("resource_limit", {}))
    limits["reserve_vram_bytes"] = max(limits.get("reserve_vram_bytes", 0), window.budget.get("reserve_vram_bytes") or 0)
    resources = []
    shapes = [(args.max_seq_len, args.device_batch_size, args.total_batch_size)]
    if context > args.max_seq_len:
        shapes.append((context, 1, context))
    if stage:
        shapes.append(tuple(integer(stage, key) for key in ("max-seq-len", "device-batch-size", "total-batch-size")))
    for length, micro, batch in dict.fromkeys(shapes):
        report = resource_preflight(
            replace(model, sequence_len=length), root, micro_batch=micro, sequence_len=length,
            global_batch_tokens=batch, device=profile["device"], dtype=args.compute_dtype,
            attention_backend=args.attention_backend, resource_limit=limits, checkpoint=ops["checkpoint"],
            training_budget=ops["training_budget"])
        if report["blockers"]:
            raise ValueError(f"Stage capacity blocked: {report['blockers']}")
        resources.append(report)
    estimate = max(r["storage"]["estimated_version_bytes"] for r in resources)
    cap = window.budget.get("checkpoint_bytes")
    if cap and estimate > cap:
        raise ValueError("Checkpoint budget cannot fund one model and optimizer publication")
    ops["checkpoint"]["estimated_version_bytes"] = max(estimate, ops["checkpoint"].get("estimated_version_bytes", 0))
    # The estimate goes into the immutable policy, not the free-memory measurements.
    sft = admission._sft(stage, tok, recipe, ops.get("data_quality")) if stage else {}
    sources = admission._inventory(spec, tok, args, spec.get("mid_training"))
    spec["training_inputs"] = dict(sources=sources, sft_files=sft.get("files", {}))
    restored = admission._restore(root, spec, ops)
    return dict(status="READY_WITH_WARNINGS", resources=resources, sources=sources, sft=sft, resume=restored,
                plan_sha256=digest(spec), warnings=["Capacity is estimated. Lease completion is not guaranteed."])


def _bind_isolation(spec, data_root):
    """Use the proved originals for training and the hashes of Test for promotion gates."""
    from nanochat.dataset_isolation import audit_split_isolation
    from nanochat.lifecycle_isolation import bind_report
    from nanochat.training_routes.data_exposure import base_records, source_record

    view = spec.get("parquet_view")
    reports = spec["training_ops"].get("data_quality", {}).get("isolation_reports", {})
    sources = []
    proofs = {}
    for stage in spec["stages"]:
        mode = stage["mode"]
        if mode not in ("base", "sft"):
            continue
        name, option = ("base", "dataset-path") if mode == "base" else ("dialogue", "sft-dataset-path")
        directory = (Path(data_root) / name).resolve()
        inventory = audit_split_isolation(directory, check_text=False)
        proof = bind_report(reports[mode], inventory)
        if view is not None:
            original = {name + "/" + Path(row["path"]).relative_to(directory).as_posix(): row["sha256"]
                        for row in inventory["shards"]}
            staged = {key: digest for key, digest in view["shards"].items() if key.startswith(name + "/")}
            if original != staged:
                raise ValueError(f"The staged {mode.upper()} view differs from its complete source isolation report")
        if mode == "base":
            sources.extend(base_records({"shards": inventory["shards"], "lifecycle": {"dataset": proof}}))
        else:
            roles = {"train": "STAGE_TRAIN", "val": "STAGE_VALIDATION"}
            sources.extend(source_record(row["path"], row["sha256"], roles[row["split"]], "distill",
                                         representation="dialogue_parquet") for row in inventory["shards"]
                           if row["split"] in roles)
            sealed = proof["sealed_test_keys"]
            sources.append(source_record(sealed["path"], sealed["sha256"], "SEALED_FINAL_TEST", "cpt",
                                         representation="protected_keys"))
        proofs[mode] = proof
        _replace(stage, option, str(directory))
        _replace(stage, "data-isolation-report", proof["report"]["path"])
        if "--strict-data-isolation" not in stage["args"]:
            stage["args"].append("--strict-data-isolation")
    spec["formal_window"]["dataset_proofs"] = proofs
    spec["formal_window"]["exposure_sources"] = sources
    if view is not None:
        view["sealed_test_sources"] = [row for row in sources if row["data_role"] == "SEALED_FINAL_TEST"]
