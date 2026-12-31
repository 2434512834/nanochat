"""Formal single-host admission. The preview modes never call this module."""
from collections import Counter
from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from eval.fixed_scoring import sha256_file
from nanochat import local_recipe
from nanochat.checkpoint_manager import _verify_candidate_checkpoint, tokenizer_sha256
from nanochat.offline import configure_offline_environment
from nanochat.tokenizer import RustBPETokenizer, TOKENIZER_SNAPSHOT_FILENAME
from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes.budgets import integer
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.pipeline_audit import stage_sources
from scripts import mid_train, sft_cycle
from scripts.training_cli import base_parser


def offline(config):
    if config.get("offline", {}).get("enabled", True) is not True:
        raise ValueError("Formal local admission requires offline mode")
    os.environ.update(NANOCHAT_OFFLINE="1", NANOCHAT_DENY_EXTERNAL="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1",
                      DO_NOT_TRACK="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    configure_offline_environment()


def missing_assets(spec):
    """Collect missing local files before launching expensive view preparation."""
    from scripts.training_cycle import NATIVE
    missing = []

    def require(stage, path, expected=None, *, parquet=False):
        path = Path(path).expanduser()
        exists = any(p.is_file() for p in path.rglob("*.parquet")) if parquet else path.is_file()
        if not exists:
            missing.append(dict(stage=stage, path=str(path.resolve()), sha256=expected,
                                action="Supply the pinned local asset or correct its path before admission"))

    config = spec["training_ops"]
    token = config.get("tokenizer", {})
    expected = token.get("sha256") or os.getenv("NANOCHAT_TOKENIZER_SHA256")
    for split in ("train", "val", "test"):
        require("base", Path("data/base") / split, parquet=True)
    for gate in spec["evaluations"]:
        require("evaluation", gate["suite"], gate["sha256"])
    for stage in spec["stages"]:
        mode = stage["mode"]
        if mode == "sft" and "local_recipe" in stage:
            plan = sft_cycle.validate(stage)
            expected = expected or plan["tokenizer"]
            for source in plan["spec"]["sources"]:
                name = "sft/" + source["id"]
                directory = Path(source["path"])
                files = plan.get("source_audit", {}).get("files", {}).get(source["id"]) or source.get("files")
                if files:
                    for path, sha in files.items():
                        if path.startswith("review/") and "review" in source:
                            require(name, Path(source["review"]) / path.removeprefix("review/"), sha)
                        else:
                            require(name, directory / path, sha)
                elif source["kind"] == "lccc":
                    for split in ("train", "val"):
                        require(name, directory / split, parquet=True)
                else:
                    for split in ("train", "dev"):
                        require(name, directory / (split + ".jsonl"))
                    if source["kind"] != "jsonl":
                        require(name, directory / "manifest.json", source.get("manifest_sha256"))
        elif mode == "sft":
            for split in ("train", "val", "test"):
                require(mode, Path("data/dialogue") / split, parquet=True)
        elif mode == "indexer":
            for split in ("train", "validation"):
                require(mode, stage[split])
        elif mode in NATIVE:
            for label, path, _ in stage_sources(dict(stage, mode=NATIVE[mode])):
                require(mode + "/" + label, path)
    directory = Path(token.get("directory", Path(spec["run_dir"]) / "tokenizer"))
    require("tokenizer", directory / TOKENIZER_SNAPSHOT_FILENAME, expected)
    mid = spec["mid_training"]
    for key in ("replay", "replay_validation"):
        require("mid/" + key, mid[key])
    for stage in mid["stages"]:
        name = stage["name"]
        pins = config.get("data_sources", {}).get(name, {}).get("sha256", {})
        for split in ("train", "validation"):
            require("mid/" + name, stage[split], pins.get(split))
        for task, path in stage.get("tasks", {}).items():
            if not any(item["train"] == path for item in mid["stages"]):
                require("mid/" + name + "/" + task, path)
    for split, path in spec.get("self_improve", {}).items():
        if split in {"train", "validation", "dev", "test"}:
            require("self_improve/" + split, path)
    if "continual_config" in spec:
        require("continual", spec["continual_config"])
    return missing


def _tokenizer(config, spec, recipe):
    settings = config.setdefault("tokenizer", {})
    directory = Path(settings.get("directory", Path(spec["run_dir"]) / "tokenizer")).expanduser().resolve()
    settings["directory"] = str(directory)
    expected = settings.get("sha256") or (recipe and recipe["tokenizer"]) or os.getenv("NANOCHAT_TOKENIZER_SHA256")
    snapshot = directory / TOKENIZER_SNAPSHOT_FILENAME
    if not snapshot.is_file():
        raise FileNotFoundError(f"tokenizer: missing {snapshot}, required SHA256={expected or 'unbound'}. "
                                "Supply the local tokenizer directory used by the recipe.")
    tok = RustBPETokenizer.from_directory(directory, expected_sha256=expected)
    sha = tokenizer_sha256(tok)
    if os.getenv("NANOCHAT_TOKENIZER_SHA256") not in (None, sha):
        raise ValueError("NANOCHAT_TOKENIZER_SHA256 differs from the selected tokenizer")
    settings["sha256"] = sha
    vocab = tok.get_vocab_size()
    if vocab != integer(spec["stages"][0], "vocab-size"):
        raise ValueError(f"Tokenizer vocabulary {vocab} differs from the launch plan")
    names = ("<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>")
    ids = [tok.get_bos_token_id(), *[tok.encode_special(k) for k in names]]
    text = "中文 test 123\n"
    if len(set(ids)) != len(ids) or not all(0 <= n < vocab for n in ids) or tok.decode(tok.encode(text)) != text:
        raise ValueError("Tokenizer special IDs or roundtrip invalid")
    return tok


def install_tokenizer(root, settings):
    """Publish only the locally pinned tokenizer artifacts, never a recursive cache copy."""
    from nanochat.tokenizer import TOKENIZER_MANIFEST_FILENAME
    target = root / "tokenizer"
    source = Path(settings["directory"])
    if target.is_symlink():
        raise ValueError("Unexpected tokenizer directory link")
    if not target.exists():
        with TemporaryDirectory(dir=root) as scratch:
            stage = Path(scratch) / "tokenizer"
            stage.mkdir()
            for name in (TOKENIZER_SNAPSHOT_FILENAME, TOKENIZER_MANIFEST_FILENAME, "token_bytes.pt"):
                path = source / name
                if path.is_symlink():
                    raise ValueError(f"Unexpected tokenizer link {path}")
                if path.is_file():
                    shutil.copyfile(path, stage / name)
            RustBPETokenizer.from_directory(stage, expected_sha256=settings["sha256"])
            stage.rename(target)
    RustBPETokenizer.from_directory(target, expected_sha256=settings["sha256"])


def bind_mid_sources(mid, sources):
    """Bind explicit MID replacements before split guards, schedules and data hashes."""
    from nanochat.training_ops.quality_rules import ORIGINS, LONG_TYPES
    stages = {stage["name"]: stage for stage in mid["stages"]}
    if set(sources) - stages.keys():
        raise ValueError("Unknown MID source override")
    for name, source in sources.items():
        if (not isinstance(source, dict) or set(source) - {
                "train", "validation", "origin", "long_type", "dataset_version", "license", "sha256"}
                or source.get("origin", "UNKNOWN") not in ORIGINS
                or source.get("long_type", "unknown") not in LONG_TYPES):
            raise ValueError(f"Invalid MID source {name}")
        paths = {key for key in ("train", "validation") if key in source}
        pins = source.get("sha256", {})
        if (not isinstance(pins, dict) or set(pins) - {"train", "validation"}
                or any(not isinstance(v, str) or len(v) != 64 or set(v) - set("0123456789abcdef")
                       for v in pins.values())):
            raise ValueError(f"Invalid source digests for {name}")
        if paths and len(paths) != 2:
            raise ValueError(f"Supply both train and validation paths for {name}")
        if paths:
            previous = stages[name]["train"]
            stages[name].update({key: source[key] for key in paths})
            for stage in stages.values():
                tasks = stage.get("tasks", {})
                if tasks.get(name) == previous:
                    tasks[name] = source["train"]


def _jsonl(path, tok, mode, limit):
    import hashlib
    counts = Counter()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for i, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = parse_training_row(raw)
                counts["documents"] += 1
                for example in encode_row(row, mode, tok, limit):
                    counts["windows"] += 1
                    for ids, labels in example:
                        counts["inputs"] += len(ids)
                        counts["max_window"] = max(counts["max_window"], len(ids))
                        counts["supervised"] += sum(t != -100 for t in labels)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
    if not counts["supervised"] or sha256_file(path) != digest.hexdigest():
        raise ValueError(f"Empty supervision or changed bytes: {path}")
    return dict(counts, path=str(path), sha256=digest.hexdigest())


def _inventory(spec, tok, base, mid):
    from scripts.training_cycle import NATIVE
    from nanochat.dataset import get_parquet_paths
    import pyarrow.parquet as pq
    result, cache = [], {}
    view = spec.get("parquet_view") if "formal_window" in spec else spec["parquet_view"]
    for split in (("train", "val", "test") if view is not None else ()):
        for path in get_parquet_paths(split, Path(view["directory"]) / "base"):
            name = Path(path).relative_to(view["directory"]).as_posix()
            if split == "test" and view.get("sealed_test_sources"):
                result.append(dict(stage="base", split=split, path=str(path), sha256=view["shards"][name],
                                   data_role="SEALED_FINAL_TEST", consumption="reserved", basis="byte_inventory"))
                continue
            counts = Counter()
            with pq.ParquetFile(path) as shard:
                for batch in shard.iter_batches(columns=["text"], batch_size=256):
                    for text in batch.column(0).to_pylist():
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError(f"Empty BASE text in {path}")
                        length = len(tok.encode(text))
                        counts.update(documents=1, inputs=length+1, supervised=length)
            if not counts["supervised"]:
                raise ValueError(f"Zero BASE supervision in {path}")
            role = {"train": "PRETRAIN_TRAIN", "val": "STAGE_VALIDATION", "test": "PUBLIC_TEST"}[split]
            result.append(dict(counts, stage="base", split=split, path=str(path), sha256=view["shards"][name],
                               data_role=role, consumption="reserved" if split == "test" else "planned",
                               basis="raw_before_packing"))
    stages = []
    context = base.max_seq_len
    if mid is not None:
        with TemporaryDirectory() as temp:
            compiled = mid_train.compile_plan(mid, Path(temp), source_context=context)
            for stage, item in zip(compiled["stages"], mid["stages"], strict=True):
                stages.append((stage, item["context"], item))
        context = mid_train.check_context(mid, context)
    for item in spec["stages"]:
        mode = item["mode"]
        if mode == "indexer":
            stages.append((dict(mode="cpt", name=mode, args=["--train", item["train"],
                                                              "--validation", item["validation"]]), base.max_seq_len, None))
        if mode in NATIVE:
            stages.append((dict(item, name=item.get("name", mode), mode=NATIVE[mode]), integer(item, "max-seq-len", context), None))
    for stage, limit, item in stages:
        for label, path, held in stage_sources(stage):
            key = (Path(path).resolve(), stage["mode"], limit)
            if key not in cache:
                cache[key] = _jsonl(key[0], tok, key[1], limit)
            row = dict(cache[key], stage=stage["name"], task=label, split="validation" if held else "train",
                       basis="teacher_forced_reference" if stage["mode"] == "rlvr" else "before_sampling")
            if item:
                source_key = item["name"] if label in ("train", "validation") else label
                source = spec["training_ops"].get("data_sources", {}).get(source_key, {})
                row.update(origin=source.get("origin", "UNKNOWN"), long_type=source.get("long_type", "unknown"),
                           dataset_version=source.get("dataset_version"), license=source.get("license"))
                expected = source.get("sha256", {}).get(row["split"])
                if expected is not None and expected != row["sha256"]:
                    raise ValueError(f"{source_key} {label} differs from pinned SHA256 {expected}")
                if (source_key == "long" and not held and source.get("long_type") == "native_document"
                        and row["max_window"] < limit):
                    raise ValueError("Native long-document input cannot fill one context")
            if item and not held:
                plan = mid.get("supervision_budget", {}).get(item["name"], {})
                share = item["weights"][label] / sum(item["weights"].values())
                draws = item["steps"] * plan.get("global_windows", 1) * share
                row.update(weight_share=share, expected_draws=draws, expected_repeat_floor=max(0, draws-row["windows"]))
                if label == "train" and plan:
                    if math.ceil(draws) < math.ceil(plan.get("min_train_coverage", 0)*row["documents"]):
                        raise ValueError(f"{item['name']}: insufficient expected draws for required document coverage")
                    row["target"] = plan.get("train_target")
            result.append(row)
    from nanochat.training_routes.continual import files
    if "continual_config" in spec:
        policy = Path(spec["continual_config"]).resolve()
        result.append(dict(stage="continual", path=str(policy), sha256=sha256_file(policy)))
        for name, split, path in files(policy):
            result.append(dict(stage="continual", task=name, split=split, path=str(path), sha256=sha256_file(path)))
    for split, value in spec.get("self_improve", {}).items():
        if split in {"train", "dev", "validation", "test"}:
            path = Path(value).resolve()
            result.append(dict(stage="self_improve", split=split, path=str(path), sha256=sha256_file(path)))
    return result


def _sft(stage, tok, recipe, options):
    from nanochat.training_ops.quality import audit_rows
    if recipe:
        train, dev = local_recipe.replay(recipe, tok, recipe["capacity"])
        sources = recipe["spec"]["sources"]
        optional = set(recipe["spec"].get("allocation", {}).get("supplements", []))
        if {src["id"] for src in sources} - {r["source_id"] for r in train} - optional:
            raise ValueError("A configured SFT source has no selected supervision")
        audit = recipe.get("source_audit", {})
        files = audit.get("files") or _file_identity(recipe["spec"])
        groups = []
        for src in sources:
            for split, data in (("train", train), ("dev", dev)):
                rows = [r for r in data if r["source_id"] == src["id"]]
                groups.append(dict(src, source_id=src["id"], split=split, rows=rows))
        result = dict(stage["local_recipe"], files=files, source_audit=audit,
                      distribution=recipe["distribution"], data_sha256=recipe["data_sha256"])
    else:
        from tasks.lccc import LCCC
        from nanochat.chat_protocol import render_supervised_conversation
        from scripts.training_cli import sft_parser
        path = sft_parser().parse_args(stage["args"]).sft_dataset_path
        if not path:
            raise ValueError("Formal SFT requires a bound local dataset or a finite local recipe")
        cap = integer(stage, "max-seq-len")+1
        counts = Counter()

        def examples(split):
            dataset = LCCC(path, split)
            for i in range(len(dataset)):
                row = dataset[i]
                ids, mask, _ = render_supervised_conversation(tok, row)
                if len(ids) > cap or not any(mask[1:]):
                    raise ValueError(f"{path}:{split}:{i} unusable SFT example")
                if split == "train":
                    counts.update(samples=1, inputs=len(ids)-1, supervised=sum(mask[1:]))
                yield dict(row, inputs=len(ids)-1, supervised=sum(mask[1:]))
        groups = [dict(source_id="dialogue", rows=examples(split), split=split) for split in ("train", "val")]
        result = dict(path=path, distribution={"source_id": {"dialogue": counts}})
    report = audit_rows(groups, options=options)
    if report["status"] not in ("READY", "READY_WITH_WARNINGS"):
        raise ValueError(f"SFT isolation or quality blocked: {report['blockers']}")
    return dict(result, quality=report)


def _file_identity(spec):
    from nanochat.training_ops.mixture import source_files
    return source_files(spec)


def check_stage_identity(spec, stage):
    """Re-read post-admission source identities at each consuming stage."""
    mode = stage["mode"]
    if mode == "sft" and "local_recipe" in stage:
        plan = sft_cycle.validate(stage)
        if _file_identity(plan["spec"]) != spec["training_inputs"]["sft_files"]:
            raise ValueError("SFT files changed after admission")
    if mode in ("base", "sft") and not (
            "formal_window" in spec and "local_recipe" in stage and "parquet_view" not in spec):
        from scripts.text_inventory import verify_view
        view = spec["parquet_view"]
        verify_view(Path(view["directory"]), view)
    name = stage.get("name", mode)
    for item in spec["training_inputs"]["sources"]:
        if item["stage"] in {name, "continual"} and item["stage"] != "base" and sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"{name} changed after admission: {item['path']}")


def _restore(root, spec, config):
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    from nanochat.training_ops.resource_budget import read_budget, budget_config
    if not (root / "plan.json").is_file():
        if root.exists() and any(root.iterdir()):
            raise ValueError("New training requires an empty run directory")
        return []
    if parse_training_row((root / "plan.json").read_bytes()) != spec:
        raise ValueError("Run plan, source identities or configuration changed")
    if any((root / name).exists() for name in ("final.json", "selection.json")):
        raise ValueError("Selection already frozen")
    items = []
    for family in sorted(set(CHECKPOINT_FAMILIES.values())):
        for directory in sorted((root / family).glob("*")):
            source = spec.get("formal_window", {}).get("source")
            if source and directory.name == "imported-parent" and family == CHECKPOINT_FAMILIES[source["family"]]:
                # An immutable model-only SFT input is never a continuation checkpoint.
                imported = _verify_candidate_checkpoint(directory, source["step"], purpose="model")
                if imported["checkpoint_id"] != source["checkpoint_id"]:
                    raise ValueError("The imported SFT parent changed")
                continue
            steps = [int(p.stem[5:]) for p in directory.glob("meta_*.json") if p.stem[5:].isdigit()]
            if not steps:
                continue
            step = max(steps)
            meta = _verify_candidate_checkpoint(directory, step, purpose="model")
            if "indexer_parent" not in meta:
                _verify_candidate_checkpoint(directory, step, purpose="resume")
            if meta.get("training_ops_sha256") != local_recipe.digest(config):
                raise ValueError(f"Checkpoint control identity changed: {directory}")
            if meta["tokenizer"]["sha256"] != config["tokenizer"]["sha256"]:
                raise ValueError(f"Checkpoint tokenizer changed: {directory}")
            items.append(dict(directory=str(directory), step=step, checkpoint_id=meta["checkpoint_id"]))
    ledger = root / "training_budget.json"
    if config.get("training_budget") and (items or ledger.exists()):
        budget = read_budget(ledger)
        if budget["state"]["config"] != budget_config(config["training_budget"]):
            raise ValueError("Budget configuration changed")
        eta = budget["forecast"]
        if eta["remaining_wall_seconds"] is not None and eta["remaining_wall_seconds"] <= (
                eta["reserve_seconds"] + eta["expected_step_seconds"]):
            raise ValueError("Remaining budget cannot fund an update and a save")
    if (root / "promoted.json").exists():
        parent = parse_training_row((root / "promoted.json").read_bytes())
        if not Path(parent["dir"]).resolve().is_relative_to(root):
            raise ValueError("Promoted parent outside the run")
        meta = _verify_candidate_checkpoint(Path(parent["dir"]), parent["step"], purpose="model")
        if meta["checkpoint_id"] != parent["checkpoint_id"]:
            raise ValueError("Promoted parent changed")
    return items


def preflight(spec, *, device_check):
    from nanochat.training_ops.resources import resource_preflight
    from scripts.model_scale import preview_model
    from scripts.text_inventory import verify_view
    root = Path(spec["run_dir"]).resolve()
    config = spec["training_ops"]
    failures, warnings = [], []
    report = dict(status="NOT_VERIFIED", blockers=failures, warnings=warnings, resources=[], training_executed=False,
                  offline=dict(application=True, system_isolation="NOT VERIFIED"),
                  evaluations=spec["evaluations"], evaluation_executed=False)

    def check(name, function):
        try:
            return function()
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, ImportError, OverflowError) as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            return None

    check("device", device_check)
    summary = check("budget", lambda: mid_train.budget_summary(spec))
    report["budget"] = summary
    if summary and summary["mid_budget_error"]:
        failures.append(summary["mid_budget_error"])
    base, = [s for s in spec["stages"] if s["mode"] == "base"]
    stage, = [s for s in spec["stages"] if s["mode"] == "sft"]
    args = base_parser().parse_args([*base["args"], f"--num-iterations={base['steps']}"])
    recipe = sft_cycle.validate(stage) if "local_recipe" in stage else None
    tok = check("tokenizer", lambda: _tokenizer(config, spec, recipe))
    vocab = integer(spec["stages"][0], "vocab-size")
    dtype = args.compute_dtype
    model = check("model", lambda: preview_model(args, vocab, dtype))
    from scripts.training_cli import validate_base_lr
    check("scheduler", lambda: validate_base_lr(args, base["steps"], [
        args.embedding_lr, args.unembedding_lr, args.matrix_lr, args.scalar_lr]))
    from nanochat.training_ops.resource_budget import budget_config
    budget = config.get("training_budget", {})
    budget_config(budget)
    if not any(key in budget for key in ("max_hours", "max_gpu_hours", "deadline_utc")):
        failures.append("Specify a wall-time, GPU-hour or lease deadline")
    if any(budget.get(key, 0) <= 0 for key in
           ("expected_step_seconds", "save_reserve_seconds", "validation_reserve_seconds")):
        failures.append("Specify positive step, validation and checkpoint time estimates")
    if "max_epoch" in budget:
        failures.append("Cross-stage max_epoch is undefined. Use step or token caps for formal cycles.")
    if model is not None:
        monitor = config.get("monitor", {})
        if monitor:
            from nanochat.training_ops.health import validate_monitor_config
            check("monitor", lambda: validate_monitor_config(monitor, n_layer=model.config.n_layer, vocab_size=vocab))
        for st in (base, stage):
            length = integer(st, "max-seq-len")
            batch = integer(st, "total-batch-size")
            limits = dict(config.get("resource_limit", {}))
            forecast = dict(budget)
            if st is base:
                forecast.setdefault("planned_steps", base["steps"])
            else:
                forecast.pop("planned_input_tokens", None)
                forecast.pop("planned_steps", None)
            resources = resource_preflight(
                replace(model.config, sequence_len=length), root, micro_batch=integer(st, "device-batch-size"),
                sequence_len=length, global_batch_tokens=batch, world_size=st.get("processes", 1),
                device="cuda", dtype=dtype, attention_backend=args.attention_backend, resource_limit=limits,
                checkpoint=config.get("checkpoint"), training_budget=forecast)
            failures.extend(f"{st['mode']}: {msg}" for msg in resources["blockers"])
            warnings.extend(resources["warnings"])
            report["resources"].append(dict(resources, stage=st["mode"]))
    if tok is not None:
        report["tokenizer"] = dict(config["tokenizer"], vocab_size=tok.get_vocab_size())
        for st in spec["stages"]:
            if "qwen4_teacher" in st:
                from scripts.qwen4_teacher import check_student_inputs
                check("local teacher", lambda: check_student_inputs(st, tok))
            if st["mode"] == "cold_start":
                from nanochat.reasoning.tasks import check_cold
                check("cold start", lambda: check_cold(st, tok))
        report["sft"] = check("SFT", lambda: _sft(stage, tok, recipe, config.get("data_quality")))
        if report["sft"]:
            warnings.extend(report["sft"]["quality"]["warnings"])
        report["sources"] = check("stage inventory", lambda: _inventory(spec, tok, args, spec["mid_training"]))
        if report["sources"] and report["sft"]:
            spec["training_inputs"] = dict(sources=report["sources"], sft_files=report["sft"].get("files", {}))
    view = spec["parquet_view"]
    check("view", lambda: verify_view(Path(view["directory"]), view))
    report["resume"] = check("resume", lambda: _restore(root, spec, config))
    if summary:
        # A finite packed epoch has a bounded, data-dependent update count.
        # The lower bound suffices to reject a provably insufficient lease.
        updates = sum(max(0, row.get("steps") or row.get("updates", 0)) for row in summary["stages"])
        if recipe:
            tokens = sum(r["inputs"] for r in recipe["distribution"]["source_id"].values())
            updates += math.ceil(tokens / integer(stage, "total-batch-size"))
        updates += (summary["self_improve_rounds"] or 0) * (summary["self_improve_steps_per_round"] or 0)
        seconds = (updates * budget.get("expected_step_seconds", 0) + budget.get("save_reserve_seconds", 0)
                   + budget.get("validation_reserve_seconds", 0))
        report["cycle_estimate"] = dict(planned_updates_floor=updates, estimated_seconds=seconds,
                                       estimated_gpu_hours=seconds/3600, measured=False)
        if any(budget.get(k, math.inf) * 3600 < seconds for k in ("max_hours", "max_gpu_hours")):
            failures.append("Cycle duration estimate exceeds the wall-time or GPU-hour budget")
        if "deadline_utc" in budget:
            import time
            from nanochat.training_ops.resource_budget import _timestamp
            charged = 0
            ledger = root / "training_budget.json"
            if ledger.is_file():
                from nanochat.training_ops.resource_budget import read_budget
                charged = read_budget(ledger)["state"]["used"]["steps"]
            remaining = seconds - min(charged, updates) * budget["expected_step_seconds"]
            if time.time() + remaining >= _timestamp(budget["deadline_utc"]):
                failures.append("Estimated remaining training exceeds the lease deadline")
        if budget.get("max_steps", math.inf) < updates:
            failures.append("Step budget does not cover all planned training stages")
        minimum_inputs = sum(row.get("planned_input_tokens", 0) for row in summary["stages"])
        minimum_targets = sum(row.get("planned_tokens") or row.get("supervised_tokens") or 0
                              for row in summary["stages"])
        if recipe:
            minimum_inputs += tokens
        if budget.get("max_input_tokens", math.inf) < minimum_inputs + summary["mid_input_ceiling"]:
            failures.append("Input budget cannot cover planned BASE/SFT slots and reserved MID windows")
        if budget.get("max_supervised_tokens", math.inf) < minimum_targets:
            failures.append("Supervision cap below the sum of required training floors")
    for item in report.get("sources") or []:
        if item.get("stage") == "long" and item.get("task") == "train" and item.get("long_type") in ("unknown", "concatenated"):
            warnings.append("MID long documents are concatenated or unclassified. Long-range dependence NOT VERIFIED")
    report["warnings"] = list(dict.fromkeys(warnings))
    report["status"] = "BLOCKED" if failures else ("READY_WITH_WARNINGS" if warnings else "READY")
    report["plan_sha256"] = local_recipe.digest(spec)
    return report
