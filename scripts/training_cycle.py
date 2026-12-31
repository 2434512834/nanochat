"""Version 2 curriculum. Only promoted model IDs may feed the next stage."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from contextlib import contextmanager

from filelock import FileLock

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, _read_metadata, _sync_directory, _verify_candidate_checkpoint, find_last_step
from nanochat.checkpoint_selection import resolve_checkpoint
from nanochat.cycle_manifest import CycleManifest, digest as cycle_digest
from nanochat.model_eligibility import EXCLUDED_IDS, require_eligible
from nanochat.run_identity import _write_json_atomic
from nanochat.training_ops.formal_registry import FORMAL_ORDER, NATIVE, option_values, require_parent, validate_native_identity
from eval.promotion import assess, assess_stage, track_domains, validate_stage_promotion
from eval import capabilities
from eval.fixed_scoring import load_suite, sha256_file
from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes import session_audit
from nanochat.training_routes.pipeline_audit import audit_stage_splits, imported_reward, reward_sources
from nanochat.training_routes.data_exposure import checkpoint_history

ORDER = ("tokenizer", FORMAL_ORDER[0], "indexer", *FORMAL_ORDER[1:-1], "agent", FORMAL_ORDER[-1])


def stage_tag(mode, parent, index, *, post_training_loop=False):
    # A fresh SFT from an SFT checkpoint must have a different output tag.
    if mode == "sft" and parent["family"] != "sft" and not post_training_loop:
        return Path(parent["dir"]).name
    return f"stage{index}"


def publish(path, obj):
    _write_json_atomic(path, obj)
    _sync_directory(path.parent)


def validate(spec):
    if "strict_policy" in spec:
        from eval.strict import validate_policy
        policy = spec["strict_policy"]
        validate_policy(parse_training_row(Path(policy).read_bytes()) if isinstance(policy, str) else policy)
        if "test" in spec.get("self_improve", {}) or "capabilities" in spec or "capabilities_file" in spec:
            raise ValueError("Strict runs separate training probes, development and final reporting")
        if any(g["min_accuracy"] <= 0 or g["max_drop"] > .02 for g in spec["evaluations"]):
            raise ValueError("Strict training requires positive accuracy and max_drop <= 0.02")
    if "context_checks" in spec:
        from eval.context_curriculum import validate_checks
        validate_checks(spec["context_checks"])
    stages = spec["stages"]
    modes = [s["mode"] for s in stages]
    if "stage_promotion" in spec:
        available = set(modes)
        if "mid_training" in spec:
            available.add("cpt")
        validate_stage_promotion(spec["stage_promotion"], available)
    if "formal_window" in spec:
        from nanochat.training_ops.formal_recipe import validate_order
        validate_order(spec)
    else:
        if modes[:2] != ["tokenizer", "base"] or modes != sorted(modes, key=ORDER.index):
            raise ValueError("Expected tokenizer, base, then ordered curriculum stages")
        if any(modes.count(m) > 1 for m in ORDER if m not in ("context", "cpt", "distill")):
            raise ValueError("Only context, distill and cpt stages may repeat")
    if "post_training_loop" in spec:
        loop = spec["post_training_loop"]
        if "formal_window" in spec or "training_ops" in spec:
            raise ValueError("A dynamic post-training loop needs the ordinary V2 launcher")
        if (not isinstance(loop, dict) or set(loop) != {"rounds", "stages"}
                or type(loop["rounds"]) is not int or loop["rounds"] < 1
                or not isinstance(loop["stages"], list) or not loop["stages"]):
            raise ValueError("Expected a positive round count and nonempty post-training stages")
        allowed = {"sft", "distill", "dpo", "rlvr", "joint", "agent"}
        if any(item.get("mode") not in allowed for item in loop["stages"]):
            raise ValueError("Loop stages must be post-training stages")
        stages = [*stages, *loop["stages"] * loop["rounds"]]
    if "formal_window" not in spec and "cold_start" in modes and "sft" not in modes:
        raise ValueError("Cold start requires an SFT parent")
    for i, s in enumerate(stages):
        args = s.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError("Stage arguments must be strings")
        options = {a.split("=")[0] for a in args}
        if s["mode"] == "sft":
            from scripts.sft_cycle import check_inputs
            check_inputs(args)
        if options & {"--model-tag", "--num-iterations", "--model-step", "--init-source", "--output-dir",
                      "--resume", "--run-id", "--resume-step", "--resume-from-step",
                      "--load-optimizer", "--init-model-tag", "--init-checkpoint-id", "--diagnostic-init"}:
            raise ValueError("The cycle manages checkpoint selection and steps")
        if "local_recipe" in s:
            from scripts import sft_cycle
            sft_cycle.validate(s)
        elif "--conditional-embedding" in options:
            raise ValueError("Conditional SFT in a cycle requires --sft-local-recipe")
        elif i and (type(s.get("steps")) is not int or s["steps"] < 1):
            raise ValueError("Expected positive stage steps")
        elif s["mode"] == "sft" and "--sft-sampling-recipe" in options:
            from scripts.training_cli import sft_parser
            from nanochat import local_recipe
            path = sft_parser().parse_args(args).sft_sampling_recipe
            if local_recipe.read_recipe(path).get("format") == local_recipe.FORMAT:
                raise ValueError("Use --sft-local-recipe for a finite local SFT epoch")
        if s["mode"] == "base":
            from nanochat.training_config import accumulation_plan
            from nanochat.training_routes.budgets import integer
            batch = integer(s, "total-batch-size")
            context = integer(s, "max-seq-len")
            micro = integer(s, "device-batch-size")
            if batch not in (None, -1) and context is not None and micro is not None:
                accumulation_plan(batch, micro, context, s.get("processes", 1))
            if context and isinstance(spec.get("mid_training"), dict):
                from scripts.mid_train import check_context
                capacity = check_context(spec["mid_training"], context)
                for item in stages:
                    if "local_recipe" in item and item["local_recipe"]["capacity"] - 1 > capacity:
                        raise ValueError("Local SFT window exceeds model capacity after MID")
        if s["mode"] == "cold_start" and not s.get("gates"):
            raise ValueError("Cold start requires a validation gate")
        if s["mode"] == "indexer":
            if args or not all(s.get(k) for k in ("train", "validation")):
                raise ValueError("Indexer uses train and validation fields without extra args")
            if s.get("compute_dtype") not in (None, "bfloat16", "float32"):
                raise ValueError("Indexer compute_dtype must be bfloat16 or float32")
            if not 0 < s.get("min_mass", 0) <= 1:
                raise ValueError("Indexer needs a positive min_mass threshold")
        if s["mode"] in NATIVE:
            validate_native_identity(s["mode"], args, production="stage_contract" in s)
        if "generate" in s and ("--train" in options or s["mode"] != "distill"):
            raise ValueError("generate supplies --train for distill only")
        if "mine" in s:
            from nanochat.training_routes.mining import mining_options
            if (s["mode"] not in ("distill", "dpo") or "generate" in s or "training_ops" in spec
                    or options & {"--task", "--online-reward", "--teacher-dir", "--self-distill"}
                    or "--preference=kto" in args or any(a == "--preference" and args[j+1:j+2] == ["kto"]
                                                         for j, a in enumerate(args))
                    or "reward" in s or not {"--train", "--validation"} <= options):
                raise ValueError("Mining requires separate train/validation prompts for response CE or offline DPO")
            mining_options(s["mine"])
        if "processes" in s and (s["mode"] not in {*NATIVE, "indexer", "base", "sft"} or type(s["processes"]) is not int
                                 or s["processes"] < 1):
            raise ValueError("processes requires Base, SFT, indexer or a native post-training stage")
        if s["mode"] in {"base","sft"} and "--expert-parallel" in options and s.get("processes",1) < 2:
            raise ValueError("Native expert parallelism requires at least two processes")
        if s.get("optional") and s["mode"] not in ("distill", "dpo", "joint", "rlvr", "agent"):
            raise ValueError("Only post-training stages may be skipped on regression")
        if "reward" in s:
            if s["mode"] not in ("rlvr", "joint", "agent", "dpo") or "--online-reward" in options:
                raise ValueError("Automatic reward heads require RLVR or DPO without --online-reward")
            if type(s["reward"]["min_accuracy"]) not in (int, float) or not 0 <= s["reward"]["min_accuracy"] <= 1:
                raise ValueError("Invalid reward threshold")
    gates = spec["evaluations"]
    if not gates:
        raise ValueError("At least one development suite is required")
    for gate in gates:
        for key in ("min_accuracy", "max_drop", "max_domain_drop"):
            if key == "max_domain_drop" and key not in gate:
                continue
            if type(gate[key]) not in (int, float) or not 0 <= gate[key] <= 1:
                raise ValueError("Invalid development thresholds")
    return stages


def execute(module, args):
    subprocess.run([sys.executable, "-m", "scripts." + module, *args], check=True)


def prepare_teacher_targets(root, stages, native, cases, audit_options):
    """Audit training prompts before any teacher sees them, then bind generated rows separately."""
    jobs = {}
    for index, stage in enumerate(stages):
        if "generate" not in stage:
            continue
        generation = stage["generate"]
        if not isinstance(generation, list) or not all(isinstance(arg, str) for arg in generation):
            raise ValueError("Teacher generation requires CLI arguments")
        prompts = option_values(generation, "--prompts")
        sources = option_values(generation, "--source")
        steps = option_values(generation, "--source-step")
        managed = ("--output", "--expected-prompts-sha256", "--expected-teacher-checkpoint-id")
        if (any(len(values) != 1 or not values[0] for values in (prompts, sources, steps))
                or any(option_values(generation, option) for option in managed)):
            raise ValueError("Teacher generation requires one prompts file and one checkpoint, with managed output")
        jobs[str(index)] = (stage, prompts[0], Path(sources[0]).resolve(), int(steps[0]))
    if not jobs:
        return {}

    raw = [dict(item, teacher_prompt_source=True, args=[*item["args"], "--train", jobs[item["name"]][1]])
           if item["name"] in jobs else item for item in native]
    approved = audit_stage_splits(raw, cases, **audit_options)
    digests = {}
    for item in native:
        index = item["name"]
        if index not in jobs:
            continue
        stage, _, checkpoint_dir, step = jobs[index]
        teacher = _verify_candidate_checkpoint(checkpoint_dir, step, purpose="model")["checkpoint_id"]
        prompts, prompt_sha = approved[index]["train"]
        bound = {"version": 1, "prompts": prompts, "prompts_sha256": prompt_sha,
                 "teacher_dir": str(checkpoint_dir), "teacher_step": step, "teacher_checkpoint_id": teacher}
        targets = root / f"teacher-{index}.jsonl"
        receipt = root / f"teacher-{index}.source.json"
        if not targets.exists():
            with TemporaryDirectory(dir=root, prefix=f".teacher-{index}-") as temporary:
                generated = Path(temporary) / "targets.jsonl"
                execute("kd_generate", [*stage["generate"], "--expected-prompts-sha256", prompt_sha,
                                        "--expected-teacher-checkpoint-id", teacher, "--output", str(generated)])
                publish(receipt, {**bound, "targets_sha256": sha256_file(generated)})
                os.replace(generated, targets)
                _sync_directory(root)
        digest = sha256_file(targets)
        if not receipt.is_file() or parse_training_row(receipt.read_bytes()) != {**bound, "targets_sha256": digest}:
            raise ValueError("Cached teacher targets differ from the audited prompts, checkpoint or output receipt")
        digests[index] = digest
        stage["args"] = [*stage["args"], "--train", str(targets)]
        item["args"] = stage["args"]
    return digests


def sft_evaluation_complete(output, step):
    from scripts.chat_sft_core import validate_sft_final_eval_report
    meta = _verify_candidate_checkpoint(output, step, purpose="model")
    path = output / f"sft_eval_{step:06d}.json"
    if not path.is_file():
        return False
    report = parse_training_row(path.read_bytes())
    validate_sft_final_eval_report(report, step, meta["checkpoint_id"], metadata=meta)
    if report["status"] == "evaluation_failed":
        return False
    if report["status"] == "evaluation_unqualified":
        raise ValueError("SFT final validation did not qualify")
    return direct_final_checkpoint(output, "sft", step=step) is not None


def direct_final_checkpoint(output, mode, *, step=None):
    labels = output / "labels.json"
    if not labels.is_file() or "final" not in parse_training_row(labels.read_bytes()):
        return None
    return resolve_checkpoint(output.parent, source=mode, purpose="initialize", model_tag=output.name, step=step)


def verify_sft_parent(output, step, expected):
    """Check the original input even when the latest save followed a restart."""
    meta = _verify_candidate_checkpoint(output, step, purpose="model")
    if not expected or meta.get("sft_parent_id") != expected:
        raise ValueError("SFT checkpoint does not descend from the promoted input")


def train_direct(stage, output, previous):
    mode = stage["mode"]
    local = "local_recipe" in stage
    if local:
        from scripts import sft_cycle
        sft_cycle.validate(stage)

    def completed_step():
        final = direct_final_checkpoint(output, mode)
        if final is None:
            return None
        if mode == "sft" and "checkpoint_id" in previous:
            verify_sft_parent(output, final.step, previous["checkpoint_id"])
        if local and not sft_cycle.complete(stage, final.metadata, final.step):
            raise ValueError("Local SFT needs a fully committed epoch before promotion")
        if not local and (final.step > stage["steps"] or mode == "base" and final.step != stage["steps"]):
            raise ValueError("Finished checkpoint differs from the cycle's update budget")
        return final.step

    args = [*stage.get("args", []), "--num-iterations", str(stage["steps"]), "--model-tag", output.name]
    completed = completed_step()
    if completed is not None:
        return completed
    if any(output.glob("meta_*.json")):
        step = find_last_step(output, purpose="resume")
        if mode == "sft" and "checkpoint_id" in previous:
            verify_sft_parent(output, step, previous["checkpoint_id"])
        if mode == "sft":
            sft_evaluation_complete(output, step)
        if not local and step > stage["steps"]:
            raise ValueError("Unexpected checkpoint past planned step")
        if not local and step < stage["steps"]:
            run_id = (_read_metadata(output, step).get("run_identity") or {}).get("run_id")
            if run_id:
                args.extend(["--resume", "--run-id", run_id])
        args.extend(["--resume-from-step" if mode == "base" else "--resume-step", str(step)])
    elif mode == "sft":
        args.extend(["--init-source", previous["family"], "--model-step", str(previous["step"]),
                     "--load-optimizer", "0"])
        if "checkpoint_id" in previous:
            args.extend(["--init-checkpoint-id", previous["checkpoint_id"]])
        if "dir" in previous and Path(previous["dir"]).name != output.name:
            args.extend(["--init-model-tag", Path(previous["dir"]).name])
    module = "base_train" if mode == "base" else "chat_sft"
    workers = stage.get("processes", 1)
    if workers > 1:
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        f"--nproc-per-node={workers}", "-m", "scripts."+module, *args], check=True)
    else:
        execute(module, args)
    completed = completed_step()
    if completed is None:
        raise ValueError(f"{mode.upper()} needs final evaluation and publication before promotion")
    return completed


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


def check_teacher_inputs(stages):
    """Bind the verified teacher data to the immutable plan, including on resume."""
    from scripts.qwen4_teacher import check_pack
    from nanochat.training_routes.pipeline_audit import stage_sources
    for stage in stages:
        if "qwen4_teacher" not in stage:
            continue
        ref = stage["qwen4_teacher"]
        directory = Path(ref["directory"])
        if (stage["mode"] != "distill" or "generate" in stage or
                check_pack(directory) != ref["manifest"]):
            raise ValueError("Qwen4 teacher identity or manifest changed")
        sources = {name: Path(path).resolve() for name, path, _ in stage_sources(stage)}
        if sources != {name: (directory / f"{name}.jsonl").resolve() for name in ("train", "validation")}:
            raise ValueError("Unexpected Qwen4 teacher paths")


def _best_candidate(records):
    # Before the first chat-qualified stage the latest accepted parent is the
    # continuation point. Monitoring scores never compete with chat candidates.
    records = [r for r in records if r.get("checkpoint_id") not in EXCLUDED_IDS]
    if not records:
        raise ValueError("No eligible production checkpoint")
    ranked = [record for record in records if "stage_promotion" not in record]
    return max(ranked, key=lambda record: record["mean"]) if ranked else records[-1]


def verify_reward_inputs(metrics, proxy, binding, source_id):
    inputs = metrics.get("inputs")
    if (not isinstance(inputs, dict) or len(inputs) != 2
            or metrics.get("source") != source_id or metrics.get("kind") != proxy["kind"]
            or type(metrics.get("accuracy")) not in (int, float) or not 0 <= metrics["accuracy"] <= 1
            or {str(Path(p).resolve()): h for p, h in inputs.items()} != dict(binding.values())
            or any(sha256_file(p) != digest for p, digest in inputs.items())):
        raise ValueError("Reward inputs, checkpoint or validation metrics changed")


def run_cycle(spec, run_native, evaluate, gate_rejected, *, admission=None, launch_args=(), window=None):
    root = Path(spec["run_dir"]).resolve()
    if ("formal_window" in spec) != (window is not None):
        raise ValueError("Formal stage selection requires the matching window launcher")
    if isinstance(spec.get("strict_policy"), str):
        spec = dict(spec, strict_policy=parse_training_row(Path(spec["strict_policy"]).read_bytes()))
    if "mid_training" in spec:
        # Bind the complete schedule into the immutable version-2 plan.
        recipe = spec["mid_training"]
        if isinstance(recipe, str):
            recipe = parse_training_row(Path(recipe).read_bytes())
        spec = dict(spec, mid_training=recipe)
    planned = validate(spec)
    if "training_ops" in spec:
        from nanochat.local_recipe import digest
        if (not admission or admission.get("status") not in ("READY", "READY_WITH_WARNINGS")
                or admission.get("plan_sha256") != digest(spec)):
            raise ValueError("Managed training requires a fresh launch_text admission for this exact plan")
    check_teacher_inputs(planned)
    view = spec.get("parquet_view")
    sessions = session_audit.enabled(spec)
    formal = spec.get("formal_window", {})
    strict_lifecycle = formal.get("strict_data_isolation", False)
    if sessions and view is None and not strict_lifecycle and any(s["mode"] == "base" or
            (s["mode"] == "sft" and "local_recipe" not in s) for s in planned):
        raise ValueError("Session isolation requires a bound Parquet view for BASE or Parquet SFT")
    if strict_lifecycle and any("qwen4_teacher" in stage for stage in planned):
        raise ValueError("Strict data isolation requires a checkpoint with verified Teacher ancestry")

    def verify_exposure(checked):
        if strict_lifecycle:
            from nanochat.training_routes.data_exposure import checkpoint_history, require_strict_history

            require_strict_history(checkpoint_history(checked))

    if view is not None:
        from scripts.text_inventory import verify_view
        verify_view(Path(view["directory"]), view)
    root.mkdir(parents=True, exist_ok=True)
    from contextlib import ExitStack
    with FileLock(str(root / ".cycle.lock"), timeout=0), base_directory(root), ExitStack() as lifecycle:
        if (root/"selection.json").exists() or (root/"final.json").exists():
            raise ValueError("Selection frozen. This run cannot resume training")
        plan = root / "plan.json"
        existing_plan = plan.exists()
        if not existing_plan:
            if "strict_policy" in spec and "mid_training" in spec:
                from scripts.mid_train import require_budget
                if window is None:
                    require_budget(spec)
                else:
                    require_budget(dict(spec, stages=[spec["formal_window"]["base_template"]]))
            if any(p.name not in {".cycle.lock", "plan.json.tmp", "plan.pending"} for p in root.iterdir()):
                raise ValueError("New curriculum requires a fresh run_dir")
            publish(plan, spec)
        if parse_training_row(plan.read_bytes()) != spec:
            raise ValueError("Plan changed. Use a fresh run_dir")
        journal = CycleManifest(root, plan, publish)
        journal.verify_outputs()
        lifecycle.enter_context(journal.attempt(existing_plan=existing_plan))
        if "training_ops" in spec:
            from nanochat.training_ops.admission import install_tokenizer
            from nanochat.training_ops.experiments import experiment
            from nanochat.training_ops.runtime import cycle_environment
            lifecycle.enter_context(cycle_environment(spec, root))
            lifecycle.enter_context(experiment(root, spec, admission, launch_args))
            install_tokenizer(root, spec["training_ops"]["tokenizer"])
        if "strict_policy" in spec and (root/"training_candidates.json").exists():
            journal.verify_outputs(include_stages=True)
            from eval.strict import read, check_inventory
            pool = read(root / "training_candidates.json")
            entries = pool["candidates"]
            for entry in entries:
                require_eligible(entry)
            best = read(root / "best.json")
            if (not entries or pool["policy"] != spec["strict_policy"]
                    or best != _best_candidate(entries)
                    or read(root / "promoted.json") != entries[-1]):
                raise ValueError("Completed cycle candidate list changed")
            if pool.get("session_isolation") != spec.get("session_isolation"):
                raise ValueError("Completed cycle session isolation changed")
            if (view is not None or sessions) and (
                    (not sessions and pool.get("inventory_digest") != view["inventory_digest"])
                    or check_inventory(root / "training.sha256") != pool.get("inventory_digest")):
                raise ValueError("Completed cycle inventory changed")
            for entry in entries:
                meta = _verify_candidate_checkpoint(Path(entry["dir"]), entry["step"], purpose="model",
                                                    verify_all_shards=True)
                if meta["checkpoint_id"] != entry["checkpoint_id"]:
                    raise ValueError("Completed cycle checkpoint changed")
                verify_exposure(meta)
            journal.finish([root / name for name in ("best.json", "promoted.json", "training_candidates.json",
                                                      "training.sha256") if (root / name).is_file()])
            return best
        if "strict_policy" not in spec and "self_improve" in spec and (root / "improvement.json").exists():
            journal.verify_outputs(include_stages=True)
            # Never reopen the sealed test set on a completed cycle restart.
            best = json.loads((root / "best.json").read_bytes())
            latest = json.loads((root / "promoted.json").read_bytes())
            for entry in (best, latest):
                require_eligible(entry)
                meta = _verify_candidate_checkpoint(Path(entry["dir"]), entry["step"], purpose="model",
                                                    verify_all_shards=True)
                if meta["checkpoint_id"] != entry["checkpoint_id"]:
                    raise ValueError("Completed cycle checkpoint changed")
            journal.finish([root / name for name in ("best.json", "promoted.json", "improvement.json")])
            return best
        expanded = list(spec["stages"])
        if "mid_training" in spec:
            from scripts.mid_train import compile_plan
            from nanochat.training_routes.budgets import integer
            recipe = spec["mid_training"]
            if window is None and any(s["mode"] in ("context", "cpt") for s in expanded):
                raise ValueError("Do not combine mid_training with explicit CPT stages")
            if window is None:
                mid = compile_plan(recipe, root, source_context=integer(expanded[1], "max-seq-len"))["stages"]
                insertion = 3 if len(expanded) > 2 and expanded[2]["mode"] == "indexer" else 2
            else:
                formal = spec["formal_window"]
                mid = compile_plan(recipe, root, source_context=formal.get("mid_input_context", formal["context"]))["stages"]
                for item in mid:
                    item.update(window_stage="mid", window_slot="mid-" + item["name"])
                insertion = next((i for i, s in enumerate(expanded)
                                  if s["mode"] not in ("tokenizer", "base", "indexer", "cpt", "context")), len(expanded))
            expanded[insertion:insertion] = mid
        stages = validate(dict(spec, stages=expanded))
        journal.register(stages)
        gates = spec["evaluations"]
        cases = [c for g in gates for c in load_suite(g["suite"], expected_sha256=g["sha256"])[0]]
        matrix = spec.get("capabilities")
        if "capabilities" in spec:
            cases.extend(capabilities.validate(matrix))
        repair_train = ()
        repair_options = {}
        if spec.get("self_improve", {}).get("strategy") == "general":
            from scripts.general_improve import inputs
            sets, repair_options["expected"] = inputs(spec["self_improve"])
            repair_train = sets["train"]
            for split, rows in sets.items():
                if split != "train":
                    cases.extend(dict(row, messages=row["prompt"], family_id=row.get("group_id", row.get("family_id")))
                                 for row in rows)
        elif "self_improve" in spec:
            from nanochat.reasoning.tasks import read_tasks
            repair = spec["self_improve"]
            if "train" in repair:
                from nanochat.reasoning.tasks import isolated
                repair_train = read_tasks(repair["train"], "train")
                isolated(repair_train, *(read_tasks(repair[k], k) for k in ("validation", "dev", "test")
                                         if k in repair))
            for split in ("validation", "dev", "test"):
                if split in repair:
                    for row in read_tasks(repair[split], split):
                        cases.append(dict(row, messages=[dict(role="user", content=row["prompt"])],
                                          family_id=row.get("group_id", row.get("family_id"))))
        anchor = None
        stages = [dict(s) for s in stages]
        for stage in stages:
            if stage["mode"] != "tokenizer" and "continual_config" in spec and not any(
                    a.split("=",1)[0] == "--continual-config" for a in stage.get("args",[])):
                stage["args"] = [*stage.get("args",[]),"--continual-config",spec["continual_config"]]
        native = [dict(s, name=str(i), mode="dpo" if "mine" in s else NATIVE[s["mode"]]) for i, s in enumerate(stages)
                  if s["mode"] in NATIVE]
        for i, stage in enumerate(stages):
            if stage["mode"] == "indexer":
                native.append(dict(name=str(i), mode="cpt", args=[
                    "--train", stage["train"], "--validation", stage["validation"]]))
        rewards = {r["name"]: r for r in reward_sources(stages)}
        native.extend(rewards.values())
        policies = set()
        for stage in stages:
            args = stage.get("args",[])
            for pos,arg in enumerate(args):
                if arg.split("=",1)[0] == "--continual-config":
                    policies.add(arg.split("=",1)[1] if "=" in arg else args[pos+1])
        imported = {i: head for i, stage in enumerate(stages)
                    if (head := imported_reward(stage, session_isolation=sessions))}
        extra = {"continual_paths": policies} if policies else {}
        if sessions:
            extra.update(session_isolation=True, parquet_view=view, repair_train=repair_train)
        elif repair_options:
            extra["repair_train"] = repair_train
        if imported:
            extra["reward_prompts"] = set().union(*(head[1] for head in imported.values()))
        if window is not None and spec["formal_window"]["source"]:
            from nanochat.training_ops.formal_window import candidate

            source_meta = candidate(spec["formal_window"]["source"])
            verify_exposure(source_meta)
            inherited = checkpoint_history(source_meta)
            if inherited["unverified_checkpoints"]:
                raise ValueError(f"Production data exposure ancestry is unverified: {inherited['unverified_checkpoints']}")
            extra["history"] = inherited
        if strict_lifecycle:
            extra["current_sources"] = formal.get("exposure_sources", ())
        local_stages = [s for s in stages if "local_recipe" in s]
        local = local_stages[0] if local_stages else None
        if local:
            from scripts import sft_cycle

            def local_rows():
                combined = ([], [])
                for item in local_stages:
                    for target, rows in zip(combined, sft_cycle.audit_rows(item, session_isolation=sessions), strict=True):
                        target.extend(rows)
                return combined

            extra["sft_rows"] = local_rows()
        teacher_outputs = prepare_teacher_targets(root, stages, native, cases, extra)
        session_digest = None
        if sessions and view is not None and "strict_policy" in spec:
            with session_audit.extended_inventory(root, view) as stream:
                bindings = audit_stage_splits(native, cases, inventory=stream, **extra)
            session_digest = sha256_file(root / "training.sha256")
        else:
            bindings = audit_stage_splits(native, cases, **extra)
        if any(bindings[index]["train"][1] != expected for index, expected in teacher_outputs.items()):
            raise ValueError("Generated teacher targets changed during the stage input audit")
        if "strict_policy" in spec:
            from eval.strict import training_hashes
            probes = training_hashes(native, cases, spec.get("self_improve"), policies,
                                     session_isolation=sessions)
            if imported:
                probes = set(probes).union(extra["reward_prompts"])
            if local:
                from nanochat.training_routes.admission import questions
                probes = set(probes).union(key.hex() for split in extra["sft_rows"]
                                           for row in split for key in questions(row["messages"]))
                if sessions:
                    from data.session_identity import compact_hash
                    probes.update(key for split in extra["sft_rows"] for row in split
                                  for key in questions(row["messages"], key=compact_hash))
        extra.pop("sft_rows", None)
        # Managed cycles installed the pinned tokenizer before resolving the stages.
        # The legacy zh bootstrap expects a single-source curriculum. A mixed
        # recipe still has its source manifests checked and is replayed below.
        tokenizer_inputs = {"stage": stages[0], "view": view}
        saved_tokenizer = journal.committed(0, tokenizer_inputs)
        if saved_tokenizer is None:
            journal.start(0, "tokenizer", tokenizer_inputs)
        if "training_ops" not in spec and local and saved_tokenizer is None:
            sft_cycle.prepare_zh_tokenizer(local, stages[0], root)
        if not (root / "tokenizer").exists():
            if "training_ops" in spec:
                raise ValueError("Pinned tokenizer disappeared after admission")
            execute("tok_train", stages[0].get("args", []))
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        sample = "中文 test 123\n"
        if tok.decode(tok.encode(sample)) != sample:
            raise ValueError("Tokenizer roundtrip failed")
        tokenizer_digest = hashlib.sha256(tok.to_snapshot_bytes()).hexdigest()
        if saved_tokenizer is None:
            journal.commit(0, artifacts=sorted(path for path in (root / "tokenizer").glob("*.json")
                                               if path.is_file()), tokenizer_sha256=tokenizer_digest)
        elif saved_tokenizer["tokenizer_sha256"] != tokenizer_digest:
            raise ValueError("Committed cycle tokenizer changed")
        if local:
            from nanochat.local_recipe import replay
            for item in local_stages:
                replay(sft_cycle.validate(item), tok, item["local_recipe"]["capacity"])
        for stage in stages:
            if "qwen4_teacher" in stage:
                from scripts.qwen4_teacher import check_student_inputs
                check_student_inputs(stage, tok)
            if stage["mode"] == "cold_start":
                from nanochat.reasoning.tasks import check_cold
                check_cold(stage, tok)
        previous = None
        accepted = []
        baseline = {}
        if window is not None:
            from nanochat.training_ops.formal_window import candidate, bind_sft_parent
            previous = spec["formal_window"]["source"]
            if previous:
                candidate(previous)
                if stages[1]["mode"] == "sft":
                    previous = bind_sft_parent(root, previous)

        def advance_context(report):
            for key, level in report["levels"].items():
                old = baseline.get(key, {}).get("scores", {})
                baseline[key] = dict(level, scores={k: max(v, old.get(k, 0))
                                                   for k, v in level["scores"].items()})

        def write_promotion():
            if accepted:
                publish(root / "best.json", _best_candidate(accepted))
                publish(root / "promoted.json", previous)

        def checkpoint_record(output, step, checked):
            data = (checked.get("training_data_identity") or (checked.get("stage_training") or {}).get("inputs")
                    or (checked.get("sft_resume") or {}).get("data_fingerprint"))
            return dict(dir=str(output), step=step, checkpoint_id=checked["checkpoint_id"],
                        manifest_sha256=cycle_digest(checked.get("checkpoint_manifest")),
                        run_identity=checked.get("run_identity"), data_sha256=cycle_digest(data))

        def verify_base_inputs(checked):
            identity = checked.get("training_data_identity")
            if not identity:
                return
            from nanochat.dataset_isolation import _audit_inventory, checked_sha256, split_inventory
            config = checked.get("user_config") or {}
            dataset = config.get("dataset_path") or os.environ.get("NANOCHAT_DATASET_DIR")
            shards = identity["shards"]
            if dataset:
                expected = {split: [(row["source"], row["path"]) for row in shards if row["split"] == split]
                            for split in identity["splits"]}
                inventory, _ = _audit_inventory(dataset, split_inventory, config.get("continual_config"))
                if inventory != expected:
                    raise ValueError("Committed BASE dataset inventory changed")
            for entry in [*shards, *identity["manifests"]]:
                path = Path(entry["path"])
                actual = checked_sha256(path)[0] if path.is_file() else None
                if actual != entry["sha256"]:
                    raise ValueError(f"Committed BASE dataset input changed: {path}")

        def promote(i, stage, output, step, family, expected_id=None):
            nonlocal previous, anchor
            mode = stage["mode"]
            checked = _verify_candidate_checkpoint(output, step, purpose="model", verify_all_shards=True)
            require_eligible(checked)
            verify_exposure(checked)
            uid = checked["checkpoint_id"]
            if "continual_config" in spec and not checked.get("continual"):
                raise ValueError(f"{mode} checkpoint missing continual validation")
            if expected_id and uid != expected_id:
                raise ValueError("Candidate changed during promotion")
            checkpoint = checkpoint_record(output, step, checked)
            artifacts = []
            if isinstance(i, int):
                journal.evaluating(i, checkpoint)
            scores = []
            domains = []
            for j, gate in enumerate(gates):
                with TemporaryDirectory(dir=root) as temp:
                    report = evaluate(gate, output, step, uid, Path(temp))
                    result = json.loads(report.read_bytes())
                    path = root / f"eval-{i}-{j}.json"
                    publish(path, result)
                    artifacts.append(path)
                    scores.append(result["scoring"]["normalized"]["overall"]["accuracy"])
                    domains.append(result["scoring"]["normalized"].get("by_domain"))
            record = dict(mode=mode, family=family, dir=str(output), step=step,
                          checkpoint_id=uid, scores=scores, mean=sum(scores)/len(scores))
            if "stage_contract" in stage:
                record["stage_contract"] = stage["stage_contract"]
            if "continual" in checked:
                record["domain_best"] = checked["continual"]["best"]
                record["domain_metrics"] = checked["continual"]["history"][-1]["end"]
            if "name" in stage:
                record["name"] = stage["name"]
            rule = spec.get("stage_promotion", {}).get(mode)
            chat_parent = next((item for item in reversed(accepted) if "best_scores" in item), None)
            if window is not None and chat_parent is None:
                source = spec["formal_window"]["source"]
                if source and "best_scores" in source:
                    chat_parent = source
            passed = assess(gates, scores, chat_parent)
            if rule:
                record["chat_thresholds_passed"] = passed
                record["stage_promotion"] = assess_stage(mode, rule, checked)
                passed = record["stage_promotion"]["passed"]
            else:
                best, failures = track_domains(gates, domains, chat_parent)
                if best:
                    record.update(best_domains=best, domain_regressions=failures)
                    passed = passed and not failures
                record["best_scores"] = ([max(a, b) for a, b in zip(chat_parent["best_scores"], scores)]
                                         if chat_parent else scores)
            policies = spec.get("training_ops", {}).get("regression_guard", {})
            if policies:
                from nanochat.training_ops.curriculum import stage_guard
                protected = stage_guard(policies, gates, domains, record, previous)
                passed = passed and protected
            if matrix:
                result_path = root / f"capabilities-{i}.json"
                candidate = capabilities.evaluate(matrix, output, step, uid, result_path, anchor)
                record["capability_report"] = str(result_path)
                artifacts.append(result_path)
                artifacts.extend(output_file for output_file in root.glob(f"capabilities-{i}-*")
                                 if output_file.is_file() and output_file.suffix == ".json")
                record["capability_failures"] = candidate["failures"]
                passed = passed and candidate["passed"]
            if "context_checks" in spec and mode in ("base", "indexer", "cpt", "context"):
                from eval.context_curriculum import evaluate_checkpoint
                report = evaluate_checkpoint(output, step, uid, spec["context_checks"], baseline)
                path = root / f"context-{i}.json"
                publish(path, report)
                artifacts.append(path)
                record["context_failures"] = report["failures"]
                passed = passed and not report["failures"]
                if passed:
                    # Compare to the best score so far per task, preventing cumulative drift.
                    advance_context(report)
            decision = root / f"decision-{i}.json"
            publish(decision, dict(candidate=record, passed=passed, parent=previous))
            if isinstance(i, int) and (passed or (stage.get("optional") and
                                                  not record.get("regression_guard", {}).get("stop"))):
                metadata_path = output / f"meta_{step:06d}.json"
                if metadata_path.is_file() and checkpoint_record(output, step, _read_metadata(output, step)) != checkpoint:
                    raise ValueError("Candidate changed before the cycle committed its promotion")
                for path in (metadata_path, output / f"sft_eval_{step:06d}.json",
                             root / f"stage-{i}.json", root / f"reward-{i}.pt", root / f"teacher-{i}.jsonl",
                             root / f"teacher-{i}.source.json"):
                    if path.is_file():
                        artifacts.append(path)
                journal.commit(i, status="completed" if passed else "skipped",
                               artifacts=[decision, *artifacts], checkpoint=checkpoint,
                               evaluation={"status": "completed", "passed": passed})
            if not passed:
                if stage.get("optional") and not record.get("regression_guard", {}).get("stop"):
                    return False
                details = ", ".join(
                    f"{Path(g['suite']).name} {score:.2%} (minimum {g['min_accuracy']:.2%})"
                    for g, score in zip(gates, scores, strict=True)
                )
                if rule:
                    observed = record["stage_promotion"]["observed"]
                    details = f"{rule['metric']} {observed:.6g} ({rule['op']} {rule['value']})"
                elif record.get("domain_regressions"):
                    details += f" domain regressions {record['domain_regressions']}"
                raise gate_rejected(
                    f"{mode} failed evaluation. Previous promotion retained. "
                    f"{details}. See {root / f'decision-{i}.json'}"
                )
            if matrix:
                anchor = candidate
            previous = record
            accepted.append(record)
            write_promotion()
            return True

        def restore_promotion(index, entry, output, checked=None):
            nonlocal previous, anchor
            decision = parse_training_row((root / f"decision-{index}.json").read_bytes())
            if decision["parent"] != previous or decision["passed"] != (entry["status"] == "completed"):
                raise ValueError(f"Committed stage {index} promotion or parent changed")
            checkpoint = entry.get("checkpoint")
            if decision["passed"] and checkpoint is None:
                raise ValueError(f"Committed stage {index} has no checkpoint binding")
            if checkpoint is not None:
                if Path(checkpoint["dir"]) != output:
                    raise ValueError(f"Committed stage {index} output directory changed")
                if checked is None:
                    checked = _verify_candidate_checkpoint(output, checkpoint["step"], purpose="model",
                                                           verify_all_shards=True)
                require_eligible(checked)
                verify_exposure(checked)
                if checkpoint_record(output, checkpoint["step"], checked) != checkpoint:
                    raise ValueError(f"Committed stage {index} checkpoint changed")
                if entry["mode"] == "base":
                    verify_base_inputs(checked)
                candidate = decision.get("candidate")
                if candidate is None or any(candidate[key] != checkpoint[key]
                                            for key in ("dir", "step", "checkpoint_id")):
                    raise ValueError(f"Committed stage {index} decision references a different checkpoint")
            if decision["passed"]:
                previous = decision["candidate"]
                accepted.append(previous)
                if matrix:
                    anchor = parse_training_row((root / f"capabilities-{index}.json").read_bytes())
                context_name = f"context-{index}.json"
                if any(artifact["path"] == context_name for artifact in entry["artifacts"]):
                    advance_context(parse_training_row((root / context_name).read_bytes()))

        for i, stage in enumerate(stages[1:], 1):
            mode = stage["mode"]
            if "stage_contract" in stage:
                require_parent(stage["stage_contract"]["stage_id"], previous)
            if "training_ops" in spec:
                from nanochat.training_ops.admission import check_stage_identity
                check_stage_identity(spec, stage)
            family = "cpt" if mode == "indexer" else NATIVE.get(mode, mode)
            tag = stage_tag(mode, previous, i, post_training_loop="post_training_loop" in spec)
            output = root / CHECKPOINT_FAMILIES[family] / tag
            inputs = dict(stage=stage, parent=previous, tokenizer_sha256=tokenizer_digest,
                          data=(bindings or {}).get(str(i)),
                          parquet_inventory=(view or {}).get("inventory_digest"))
            entry = journal.committed(i, inputs)
            restored = window.completed(stage["window_slot"]) if window is not None else None
            if entry is not None:
                restore_promotion(i, entry, output)
                if window is not None:
                    if restored is None:
                        window.begin(stage["window_slot"], stage["window_stage"])
                        window.finish(previous)
                    elif restored != previous:
                        raise ValueError("Formal window and cycle stage disagree")
                continue
            if window is not None:
                if restored is not None:
                    decision = parse_training_row((root / f"decision-{i}.json").read_bytes())
                    if decision != dict(candidate=restored, passed=True, parent=previous):
                        raise ValueError("Formal promotion record or parent changed")
                    if restored["family"] != family or Path(restored["dir"]) != output:
                        raise ValueError("Formal promotion output changed")
                    checked = _verify_candidate_checkpoint(output, restored["step"], purpose="model",
                                                           verify_all_shards=True)
                    require_eligible(restored)
                    require_eligible(checked)
                    verify_exposure(checked)
                    checkpoint = checkpoint_record(output, restored["step"], checked)
                    if checkpoint["checkpoint_id"] != restored["checkpoint_id"]:
                        raise ValueError("Formal promotion checkpoint changed")
                    paths = [root / f"decision-{i}.json", *(root / f"eval-{i}-{j}.json" for j in range(len(gates)))]
                    paths.extend(path for path in (root / f"capabilities-{i}.json", root / f"context-{i}.json")
                                 if path.is_file())
                    journal.start(i, mode, inputs)
                    journal.commit(i, checkpoint=checkpoint, artifacts=paths,
                                   evaluation={"status": "completed", "passed": True})
                    restore_promotion(i, journal.committed(i, inputs), output, checked)
                    continue
                window.begin(stage["window_slot"], stage["window_stage"])
            write_promotion()
            journal.start(i, mode, inputs)
            step = stage["steps"]
            if mode == "indexer":
                if not any(output.glob("meta_*.json")):
                    args = ["--source-dir", previous["dir"], "--source-step", str(previous["step"]),
                            "--output-dir", str(output), "--expected-steps", str(step),
                            "--data", stage["train"], "--validation", stage["validation"],
                            "--min-mass", str(stage["min_mass"]), "--device", stage.get("device", "cpu")]
                    for key in ("convert_top_k", "lm_weight"):
                        if key in stage:
                            args.extend(["--" + key.replace("_", "-"), str(stage[key])])
                    if "initial_k" in stage:
                        args.extend(["--initial-k", str(stage["initial_k"])])
                    if stage.get("dense_warmup", False):
                        args.append("--dense-warmup")
                    if stage.get("selected_only", False):
                        args.append("--selected-only")
                    if "sparse_weight" in stage:
                        args.extend(["--sparse-weight", str(stage["sparse_weight"])])
                    if stage.get("compute_dtype") is not None:
                        args.extend(["--compute-dtype", stage["compute_dtype"]])
                    args.extend(stage.get("args", []))
                    workers = stage.get("processes", 1)
                    if workers > 1:
                        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                        f"--nproc-per-node={workers}", "-m", "scripts.indexer_train",
                                        "--expert-parallel", *args], check=True)
                    else:
                        execute("indexer_train", args)
                info = _verify_candidate_checkpoint(output, step, purpose="model")
                if (info.get("indexer_parent") != previous["checkpoint_id"] or
                        info.get("indexer_train_sha256") != sha256_file(stage["train"]) or
                        info.get("indexer_validation_sha256") != sha256_file(stage["validation"])):
                    raise ValueError("Indexer source or dataset changed")
            elif mode in NATIVE:
                if "qwen4_teacher" in stage:
                    check_teacher_inputs([stage])
                args = list(stage.get("args", []))
                if mode == "agent":
                    args[:0] = ["--require-agent-steps", "--verifier=mixed"]
                elif mode == "joint":
                    args.insert(0, "--verifier=mixed")
                source = {"dir": previous["dir"], "step": previous["step"], "checkpoint_id": previous["checkpoint_id"]}
                stage_bindings = bindings[str(i)]
                if "mine" in stage:
                    from scripts.general_improve import prepare_stage
                    args = prepare_stage(stage, source, bindings[str(i)], root / f"mined-{i}", i)
                    if not args:
                        publish(root / f"decision-{i}.json", dict(passed=False, reason="empty_mining", parent=previous))
                        if stage.get("optional"):
                            journal.commit(i, status="skipped", artifacts=[root / f"decision-{i}.json"])
                            if window is not None:
                                window.finish(previous)
                            continue
                        raise gate_rejected("No verified training candidates. Previous promotion retained.")
                    generated = dict(name=str(i), mode=family, args=args)
                    sources = [generated if item["name"] == str(i) else item for item in native]
                    stage_bindings = audit_stage_splits(sources, cases, **extra)[str(i)]
                reward_digest = imported[i][0] if i in imported else None
                if "reward" in stage:
                    import torch
                    head = root / f"reward-{i}.pt"
                    key = f"reward-{i}"
                    if not head.exists():
                        reward_inputs = {label: value[1] for label, value in bindings[key].items()}
                        execute("reward_train", [*stage["reward"]["args"], "--source-dir", source["dir"],
                                                "--source-step", str(source["step"]), "--output", str(head),
                                                "--expected-data-sha256", json.dumps(reward_inputs, sort_keys=True)])
                    raw = head.read_bytes()
                    metrics = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                    reward_digest = hashlib.sha256(raw).hexdigest()
                    verify_reward_inputs(metrics, rewards[key], bindings[key], previous["checkpoint_id"])
                    if not metrics["accuracy"] >= stage["reward"]["min_accuracy"]:
                        publish(root / f"decision-{i}.json", dict(passed=False, reason="reward", parent=previous))
                        if stage.get("optional"):
                            journal.commit(i, status="skipped", artifacts=[root / f"decision-{i}.json", head])
                            if window is not None:
                                window.finish(previous)
                            continue
                        raise ValueError("Reward validation failed")
                    args.extend(["--online-reward", str(head)])
                item = dict(name=str(i), mode=family, args=args, steps=step, output_dir=str(output),
                            gates=stage.get("gates", []), processes=stage.get("processes", 1),
                            expected_data_sha256={key: value[1] for key, value in stage_bindings.items()})
                if "stage_contract" in stage:
                    item.update(stage_contract=stage["stage_contract"], stage_mode=stage["stage_contract"]["stage_id"])
                elif mode in {"context", "cold_start", "joint"}:
                    item["stage_mode"] = mode
                manifest = root / f"stage-{i}.json"
                publish(manifest, dict(version=1, source=source, profile="formal", stages=[item]))
                try:
                    run_native(manifest)
                    if reward_digest:
                        trained = _verify_candidate_checkpoint(output, step, purpose="model")["stage_training"]
                        if trained["settings"].get("reward_sha256") != reward_digest:
                            raise ValueError("Trained checkpoint used a different reward head")
                except gate_rejected as error:
                    publish(root / f"decision-{i}.json", dict(passed=False, reason=str(error), parent=previous))
                    if stage.get("optional"):
                        journal.commit(i, status="skipped", artifacts=[root / f"decision-{i}.json", manifest])
                        if window is not None:
                            window.finish(previous)
                        continue
                    raise
            else:
                actual_step = train_direct(stage, output, previous)
                if actual_step is not None:
                    step = actual_step
            promote(i, stage, output, step, family)
            if window is not None:
                window.finish(previous)

        write_promotion()
        if "self_improve" in spec:
            from scripts.self_improve import run
            if "training_ops" in spec:
                check_stage_identity(spec, {"mode": "self_improve"})
            from uuid import uuid4
            attempt = "repair-" + uuid4().hex
            config = dict(spec["self_improve"], run_dir=str(root / attempt),
                          source=dict(dir=previous["dir"], step=previous["step"]))
            if repair_options:
                config["source"]["checkpoint_id"] = previous["checkpoint_id"]
            if "continual_config" in spec:
                config["continual_config"] = spec["continual_config"]

            def check(candidate, index):
                return promote(f"{attempt}-{index}", dict(mode="self_improve", optional=True),
                               Path(candidate["dir"]), candidate["step"], candidate.get("family", "distill"),
                               candidate["checkpoint_id"])

            def audit(repair):
                if local:
                    extra["sft_rows"] = local_rows()
                audit_stage_splits([*native, repair], cases, **extra)
                extra.pop("sft_rows", None)

            journal.start("self_improve", "self_improve", {"stage": spec["self_improve"], "parent": previous})
            publish(root / "improvement.json", run(config, promotion_check=check, audit_stage=audit, **repair_options))
            journal.commit("self_improve", artifacts=[root / "improvement.json"])
        best = _best_candidate(accepted)
        publish(root / "best.json", best)
        if "strict_policy" in spec:
            pool = dict(policy=spec["strict_policy"], candidates=accepted, training_probes=sorted(probes))
            if sessions:
                pool["session_isolation"] = spec["session_isolation"]
            inherited = spec.get("formal_window", {}).get("parent_inputs")
            if inherited:
                import shutil
                from eval.strict import check_inventory
                target = root / "training.sha256"
                if not target.exists():
                    with TemporaryDirectory(dir=root) as temp:
                        copy = Path(temp) / target.name
                        shutil.copyfile(inherited["path"], copy)
                        copy.rename(target)
                if check_inventory(target) != inherited["sha256"]:
                    raise ValueError("Inherited pretraining inventory changed")
                pool["inventory_digest"] = inherited["sha256"]
                pool["training_probes"] = sorted(set(probes).union(inherited["probes"]))
            if view is not None:
                import shutil
                verify_view(Path(view["directory"]), view)
                target = root / "training.sha256"
                if not target.exists():
                    with TemporaryDirectory(dir=root) as temp:
                        copy = Path(temp) / target.name
                        shutil.copyfile(Path(view["directory"]) / target.name, copy)
                        copy.rename(target)
                expected_digest = session_digest if sessions else view["inventory_digest"]
                if sha256_file(target) != expected_digest:
                    raise ValueError("Training inventory changed")
                pool["inventory_digest"] = expected_digest
            publish(root/"training_candidates.json", pool)
        journal.finish([root / name for name in ("best.json", "promoted.json", "training_candidates.json",
                                                  "training.sha256", "improvement.json")
                        if (root / name).is_file()])
        print(json.dumps(best))
        return best
