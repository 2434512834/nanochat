"""Prepare, check or launch a V2 text curriculum on one local CUDA host."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from eval.fixed_scoring import load_suite
from eval.promotion import evaluate_dev, GateRejected
from nanochat.flash_attention import ATTENTION_BACKENDS
from nanochat.gpu_profiles import detect
from nanochat.gpu_profiles.ampere_sm80 import DEFAULT_DSA_BACKEND, DSA_BACKENDS, SM80_DEVICES
from nanochat.training_config import accumulation_plan
from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes.pipeline_audit import audit_stage_splits, stage_sources
from nanochat.training_routes import session_audit
from scripts import training_cycle
from scripts.formal_plan import compile_recipe
from scripts.mid_train import compile_plan
from scripts.model_scale import estimate
from scripts.qwen4_teacher import PACK, read_manifest
from scripts.stage_pipeline import run_pipeline
from scripts.training_cli import add_ffn_options, base_parser, sft_parser

EXPERIMENTS = ("rtx", "3090")


def launch_attention_backend(options, gpu):
    requested = getattr(options, "attention_backend", None)
    if requested is not None:
        return requested
    if gpu == "5090" or (options.family in SM80_DEVICES and options.backbone in (None, "dsa")):
        return "sdpa"
    return "fa2"


def choose_device(family, requested, *, live):
    if not isinstance(requested, str):
        raise ValueError("Expected a GPU model name")
    requested = detect.normalize(requested)
    allowed = ("4060", "4090", "5090") if family == "rtx" else (family,)
    key = requested
    if live:
        import torch
        if int(os.getenv("WORLD_SIZE", "1")) != 1 or "LOCAL_RANK" in os.environ or "RANK" in os.environ:
            raise ValueError("Use one standalone process, without torchrun")
        if torch.cuda.device_count() != 1:
            raise ValueError("Exactly one CUDA device must be visible")
        profile = detect.resolve(requested, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
        # The A100/A800 policy is shared, but CLI hardware identity still
        # distinguishes the two devices for safety checks and run metadata.
        device_key = family if profile is not None and profile.name == "a100a800" else (
            profile.name if profile is not None else None)
        if device_key not in allowed:
            raise ValueError(f"Device 0 does not match {allowed}")
        if family == "3090":
            # Catch missing BF16 and old SDPA builds before staging a training view.
            if not torch.cuda.is_bf16_supported():
                raise ValueError("The 3090 experiment needs BF16")
            try:
                probe_gqa("cuda")
            except (RuntimeError, TypeError) as exc:
                raise ValueError(f"3090 BF16 GQA preflight failed on torch {torch.__version__}: {exc}") from exc
        key = device_key
    elif requested == "auto":
        key = allowed[0]
    if key not in allowed:
        raise ValueError(f"Expected one of {allowed}, got {key}")
    return key


def probe_gqa(device):
    """Check causal grouped KV and backward without consuming RNG."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    with torch.enable_grad():
        # All scores in each causal prefix are equal. Each KV head serves two Q heads.
        q = torch.ones((1, 4, 4, 64), dtype=torch.bfloat16, device=device, requires_grad=True)
        k = q.new_ones((1, 2, 4, 64))
        k[:, :, ::2, :2] = q.new_tensor([2, 0])
        k[:, :, 1::2, :2] = q.new_tensor([0, 2])
        k.requires_grad_()
        values = torch.tensor([2., 4., 12., 14.], device=device)
        offsets = values.new_tensor([0., 20.])
        v = (values[None, None, :, None] + offsets[None, :, None, None]).expand_as(k)
        v = v.to(q.dtype).contiguous().requires_grad_()
        out = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        dq, dk, dv = torch.autograd.grad(out.sum(), (q, k, v))

        counts = torch.arange(1, 5, device=device)
        weights = (counts[None, :] <= counts[:, None]).float() / counts[:, None]
        means = weights @ values
        expected = means[None, None, :, None] + offsets.repeat_interleave(2)[None, :, None, None]
        score_grad = weights * (values[None, :] - means[:, None]) * 64
        expected_q = score_grad @ k[0, 0].detach().float() / 8
        expected_k = (2 * score_grad.sum(dim=0) / 8)[:, None]
        expected_v = (2 * weights.sum(dim=0))[:, None]
        checks = [(out, expected), (dq, expected_q), (dk, expected_k), (dv, expected_v)]
        if not all(torch.allclose(value.float(), ref.expand_as(value), atol=.04, rtol=.015)
                   for value, ref in checks):
            raise ValueError("Invalid BF16 GQA output or gradients")


def _dsa_backend(run_dir, requested):
    if requested is not None:
        return requested
    # Older frozen BASE plans have no flag. Preserve its absence too, since
    # the cycle compares the entire argument list before resuming.
    path = Path(run_dir) / "plan.json"
    if path.is_file():
        stages = parse_training_row(path.read_bytes())["stages"]
        base = next((stage for stage in stages if stage["mode"] == "base"), None)
        if base is None:
            raise ValueError("Frozen curriculum has no BASE stage")
        return base_parser().parse_args(base["args"]).full_sequence_backend
    return DEFAULT_DSA_BACKEND


def build_plan(options, gpu):
    experiment = options.family in EXPERIMENTS
    architecture = options.backbone or "dsa"
    attention = "gqa-4" if architecture == "plain" else architecture
    spec, _ = compile_recipe(32, attention, 0, compute_dtype="bfloat16")
    # Keep the resolved hardware check in choose_device. Each child process
    # detects the visible card; exact-resume checks still own hardware identity.
    target = "ampere" if options.shared_ampere_plan else gpu
    if architecture != "dsa":
        target += "-" + architecture
    spec["run_dir"] = str(options.run_dir or Path("outputs") / f"text-{target}-p1")
    conditional = getattr(options, "conditional_embedding", False)
    if conditional:
        if not getattr(options, "sft_local_recipe", None):
            raise ValueError("--conditional-embedding requires --sft-local-recipe")
        if options.run_dir is None:
            spec["run_dir"] += "-conditional"
    if options.max_domain_drop is not None:
        for gate in spec["evaluations"]:
            gate["max_domain_drop"] = options.max_domain_drop
    if options.protect_first_answer:
        spec["self_improve"]["protect_first_answer"] = True
    if options.context_checks:
        spec["context_checks"] = parse_training_row(options.context_checks.read_bytes())
    stages = spec["stages"]
    base = stages[1]
    mid = spec["mid_training"]
    if architecture == "plain":
        base["args"] = [a for a in base["args"] if not a.startswith(("--fim-rate=", "--fim-spm-rate="))]
        base["args"].extend(["--text-profile=plain", "--mtp-depth=0", "--fim-rate=0"])
        for stage in mid["stages"]:
            if stage["objective"] == "fim":
                stage["objective"] = "ce"
                stage.pop("fim_spm_rate", None)
    sft = next(s for s in stages if s["mode"] == "sft")
    if experiment:
        # Keep the seven MID contexts and all qualification gates. No DSA indexer on GQA.
        stages[:] = [s for s in stages if s["mode"] != "indexer"]
        spec["stage_promotion"].pop("indexer", None)
        stages[0]["args"].append("--max-chars=2000000")
        depth = 6 if options.family == "3090" else 2
        base.update(steps=options.base_steps or 20, args=[
            "--dataset-path=data/base", f"--depth={depth}", "--aspect-ratio=128",
            "--head-dim=64", "--attention=gqa-2", "--max-seq-len=2048",
            "--window-pattern=L", "--device-batch-size=1", "--total-batch-size=2048",
            "--compute-dtype=bfloat16",
            "--warmup-steps=2", "--weight-decay=0", "--eval-every=10", "--eval-tokens=4096",
            "--sample-every=-1", "--core-metric-every=-1",
        ])
        for stage in mid["stages"]:
            stage["steps"] = options.mid_steps or 2
        sft["steps"] = options.sft_steps or 8
    elif options.base_microbatch is not None:
        base["args"] = [f"--device-batch-size={options.base_microbatch}"
                        if arg.startswith("--device-batch-size=") else arg for arg in base["args"]]
    if getattr(options, "base_context", None) is not None:
        base["args"] = [f"--max-seq-len={options.base_context}"
                        if arg.startswith("--max-seq-len=") else arg for arg in base["args"]]
    # Keep the card's recipe unless the caller explicitly overrides a field.
    for key in ("ffn_activation", "ffn_expansion", "ffn_hidden_dim", "ffn_align"):
        value = getattr(options, key)
        if value is not None:
            flag = "--" + key.replace("_", "-") + "="
            base["args"] = [a for a in base["args"] if not a.startswith(flag)]
            base["args"].append(f"{flag}{value}")
    if options.stage_promotion:
        spec["stage_promotion"] = parse_training_row(options.stage_promotion.read_bytes())
    profile = "auto" if options.shared_ampere_plan else gpu
    execution_mode = getattr(options, "execution_mode", None)
    execution = f"--execution-mode={execution_mode}" if execution_mode else "--cuda-graph=off"
    common = [f"--gpu-model={profile}", execution, f"--attention-backend={launch_attention_backend(options, gpu)}"]
    if options.family in SM80_DEVICES and attention == "dsa":
        backend = _dsa_backend(spec["run_dir"], options.full_sequence_backend)
        if backend is not None:
            base["args"].append(f"--full-sequence-backend={backend}")
    for stage in (base, sft):
        stage["processes"] = 1
        stage["args"].extend([*common, "--device-type=cuda"])
    base["args"].extend(["--compile-projection=off", "--compile-rmsnorm=off",
                         "--fused-ce=off", "--embedding-precision=C",
                         "--save-every=5" if experiment else "--save-every=500"])
    context = mid["stages"][-1]["context"]
    batch = context if experiment else 262144
    sft_batch = 1 if options.sft_microbatch is None else options.sft_microbatch
    sft["args"].extend([f"--max-seq-len={context}", f"--device-batch-size={sft_batch}",
                        f"--total-batch-size={batch}", f"--eval-tokens={max(batch, 2 * context)}",
                        "--eval-every=2" if experiment else "--eval-every=200"])
    # Keep all trainable stages on one rank. The indexer defaults to one rank.
    native = [*common, "--device=cuda"]
    mid.update(processes=1)
    mid["runtime_args"].extend(native)
    if options.mid_budget:
        from scripts.mid_train import apply_budget
        spec["mid_training"] = apply_budget(mid, parse_training_row(options.mid_budget.read_bytes()))
    teacher = None
    if not options.distill and not options.no_teacher:
        root = options.qwen4_teacher or PACK
        try:
            meta = read_manifest(root)
        except FileNotFoundError as error:
            raise ValueError(f"Missing teacher manifest at {root / 'manifest.json'}. "
                             "Supply --qwen4-teacher PACK, --distill TRAIN VALIDATION STEPS "
                             "or explicitly select --no-teacher.") from error
        teacher = dict(directory=str(root), manifest=meta)
    for mode in ("distill", "dpo"):
        inputs = getattr(options, mode)
        if mode == "distill" and teacher:
            steps = options.teacher_steps if options.teacher_steps is not None else meta["train"]["count"]
            inputs = root / "train.jsonl", root / "validation.jsonl", steps
        if inputs:
            train, validation, steps = inputs
            pos = training_cycle.ORDER.index(mode)
            index = next((i for i, s in enumerate(stages)
                          if training_cycle.ORDER.index(s["mode"]) > pos), len(stages))
            stages.insert(index, dict(mode=mode, steps=int(steps),
                                      args=[f"--train={train}", f"--validation={validation}",
                                            "--compute-dtype=bfloat16"],
                                      gates=[dict(split="validation", metric="loss",
                                                  op="max_increase", value=0)]))
            if mode == "distill" and teacher:
                stages[index]["qwen4_teacher"] = teacher
                stages[index]["args"].append(f"--max-seq-len={context}")
    for stage in stages:
        if stage["mode"] in training_cycle.NATIVE:
            stage["args"].extend(native)
            if options.response_active_only and stage["mode"] in ("cold_start", "distill"):
                stage["args"].append("--response-active-only")
            stage["processes"] = 1
    if getattr(options, "stage_budgets", None):
        from nanochat.training_routes.budgets import compile_budgets
        budgets = parse_training_row(options.stage_budgets.read_bytes())
        if (options.base_steps and "base" in budgets) or (options.sft_steps and "sft" in budgets):
            raise ValueError("Do not mix step overrides with a budget for that stage")
        if getattr(options, "sft_local_recipe", None) and "sft" in budgets:
            raise ValueError("A finite local SFT epoch cannot use a fixed SFT budget")
        if "distill" in budgets and (options.teacher_steps or options.distill) or "dpo" in budgets and options.dpo:
            raise ValueError("Do not override explicit teacher or DPO steps twice")
        spec["stages"] = compile_budgets(stages, budgets)
        base = spec["stages"][1]
        sft = next(s for s in spec["stages"] if s["mode"] == "sft")
    if getattr(options, "sft_local_recipe", None):
        from scripts import sft_cycle
        if options.sft_steps is not None:
            raise ValueError("Do not combine --sft-steps with a finite local SFT epoch")
        sft_cycle.bind(sft, options.sft_local_recipe, conditional_embedding=conditional)
    training_cycle.validate(spec)
    for item, parser in ((base, base_parser()), (sft, sft_parser())):
        args = parser.parse_args([*item["args"], f"--num-iterations={item['steps']}"])
        _, micro, _ = accumulation_plan(args.total_batch_size, args.device_batch_size,
                                        args.max_seq_len, item["processes"])
        if args.eval_tokens < micro:
            raise ValueError("Validation must cover a global microbatch")
        if item is base:
            estimate(args, 32768)  # meta tensors only, including head layout validation
    return spec


def check_inputs(spec, *, check_parquet=True):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from nanochat.training_routes.continual import files
    from nanochat.reasoning.tasks import read_tasks, isolated

    sessions = session_audit.enabled(spec)
    cases = [case for gate in spec["evaluations"]
             for case in load_suite(gate["suite"], expected_sha256=gate["sha256"])[0]]
    if "capabilities" in spec:
        cases.extend(training_cycle.capabilities.validate(spec["capabilities"]))
    columns = (("base", "text"), ("dialogue", "turns")) if check_parquet else ()
    if any("local_recipe" in stage for stage in spec.get("stages", [])):
        columns = columns[:1]
    for name, column in columns:
        for split in ("train", "val"):
            directory = Path("data") / name / split
            shards = sorted(directory.rglob("*.parquet"))
            if not shards:
                raise ValueError(f"Missing Parquet shards in {directory}")
            for path in shards:
                with pq.ParquetFile(path) as parquet:
                    field = parquet.schema_arrow.field(column)
                    if name == "base" and not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                        raise ValueError(f"Expected text strings in {path}")
                    if not parquet.metadata.num_rows or (name == "dialogue" and
                            not (pa.types.is_list(field.type) and pa.types.is_string(field.type.value_type))):
                        raise ValueError(f"Invalid or empty shard {path}")
    repair = spec.get("self_improve", {})
    training_cycle.check_teacher_inputs(spec.get("stages", []))
    policies = set()
    if "continual_config" in spec:
        policies.add(spec["continual_config"])
    paths = {Path(repair[k]) for k in ("train", "validation", "dev", "test") if k in repair}
    held = set()
    with TemporaryDirectory() as directory:
        mid = spec.get("mid_training")
        if isinstance(mid, str):
            mid = parse_training_row(Path(mid).read_bytes())
        from nanochat.training_routes.budgets import integer
        base = next((s for s in spec.get("stages", []) if s["mode"] == "base"), {})
        stages = []
        if mid is not None:
            stages = compile_plan(mid, Path(directory), source_context=integer(base, "max-seq-len"))["stages"]
        for s in spec.get("stages", []):
            if s["mode"] == "indexer":
                stages.append(dict(name="indexer", mode="cpt",
                                   args=["--train", s["train"], "--validation", s["validation"]]))
            elif s["mode"] in training_cycle.NATIVE:
                stages.append(dict(name=s["mode"], mode=training_cycle.NATIVE[s["mode"]], args=s["args"]))
        from nanochat.training_routes.pipeline_audit import imported_reward, reward_sources
        reward_prompts = set()
        for stage in stages:
            if head := imported_reward(stage, session_isolation=sessions):
                reward_prompts.update(head[1])
        stages.extend(reward_sources(spec.get("stages", [])))
        for s in stages:
            for _, p, validation in stage_sources(s):
                paths.add(Path(p))
                if validation:
                    held.add(Path(p))
            for index, arg in enumerate(s["args"]):
                if arg == "--continual-config":
                    policies.add(s["args"][index + 1])
                elif arg.startswith("--continual-config="):
                    policies.add(arg.split("=", 1)[1])
        for policy in policies:
            for _, split, path in files(policy):
                paths.add(path)
                if split == "validation":
                    held.add(path)
        # Parquet prompt isolation must also see validation rows from the other stages.
        validation_cases = []
        for path in sorted(paths):
            with path.open(encoding="utf8") as stream:
                count = 0
                for count, line in enumerate(stream, 1):
                    try:
                        row = parse_training_row(line)
                        if path in held:
                            messages = next((row[k] for k in ("messages", "prompt", "text") if k in row), None)
                            if not messages:
                                raise ValueError("Missing held-out prompt")
                            validation_cases.append(dict(messages=messages))
                    except ValueError as error:
                        raise ValueError(f"{path}:{count} {error}") from error
                if not count:
                    raise ValueError(f"Empty input {path}")
                for s in spec.get("stages", []):
                    if s["mode"] == "indexer" and path == Path(s["train"]) and count != s["steps"]:
                        raise ValueError(f"{path} has {count} documents, expected {s['steps']} indexer steps")
        tasks = {k: read_tasks(repair[k], k) for k in ("train", "validation", "dev", "test") if k in repair}
        if tasks:
            isolated(*tasks.values())
        for split in ("validation", "dev", "test"):
            for row in tasks.get(split, []):
                cases.append(dict(row, messages=row["prompt"], family_id=row.get("group_id", row.get("family_id"))))
        local = next((s for s in spec.get("stages", []) if "local_recipe" in s), None)
        sft_rows = None
        if local:
            from scripts import sft_cycle
            sft_rows = sft_cycle.audit_rows(local, session_isolation=sessions)
            validation_cases.extend(dict(messages=row["messages"]) for row in sft_rows[1])
        audit_stage_splits(stages, cases, continual_paths=policies, reward_prompts=reward_prompts,
                           sft_rows=sft_rows, session_isolation=sessions,
                           parquet_view=spec.get("parquet_view") if sessions else None,
                           repair_train=tasks.get("train", ()) if sessions else (),
                           current_sources=spec.get("formal_window", {}).get("exposure_sources", ()))
    return cases + validation_cases


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    families = (*EXPERIMENTS, *SM80_DEVICES)
    if len(argv) >= 2 and argv[0] in families and argv[1] == "evidence":
        from scripts.evidence_train import main as run_evidence
        return run_evidence(argv[2:], gpu_family=argv[0])
    if len(argv) >= 2 and argv[0] in families and argv[1] == "ablation":
        from scripts.scaling_law import main as run_grid
        return run_grid(ablation=True, argv=argv[2:], gpu_family=argv[0])
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="BASE comparisons: ablation SPEC --output DIR [--only MODULE] "
                                            "[--estimate | --execute | --resume-grid]. "
                                            "Single-device evidence training: evidence --help")
    parser.add_argument("family", choices=families)
    parser.add_argument("--gpu-model", default="auto", type=detect.normalize,
                        help="Offline RTX plan defaults to 4060. --run detects and verifies the GPU")
    parser.add_argument("--run-dir", type=Path)
    add_ffn_options(parser)
    parser.add_argument("--shared-ampere-plan", action="store_true",
                        help="Use a common A100/A800 plan identity. Hardware resume checks still apply")
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS,
                        help="Attention backend (default: FA2 on supported dense CUDA runs)")
    parser.add_argument("--backbone", choices=("dsa", "gqa-4", "plain"),
                        help="A100/A800 architecture. plain uses GQA-4, SwiGLU and standard residuals")
    parser.add_argument("--base-microbatch", type=int, help="BASE sequences per device at fixed global tokens")
    parser.add_argument("--full-sequence-backend", choices=DSA_BACKENDS,
                        help="A100/A800 DSA BASE only. New plans use torch within DSA shape limits")
    parser.add_argument("--base-context", type=int, help="BASE training window, requires an exactly divisible batch")
    parser.add_argument("--sft-local-recipe", "--sft-sampling-recipe", type=Path,
                        help="Frozen local-sft-v1 file for exactly one SFT epoch")
    parser.add_argument("--training-ops", type=Path, help="Offline admission, monitoring and budget JSON")
    parser.add_argument("--resume", action="store_true", help="Require the existing frozen plan with --run")
    parser.add_argument("--conditional-embedding", action="store_true",
                        help="Enable four-level compression embeddings in the local SFT epoch")
    parser.add_argument("--sft-microbatch", type=int, help="SFT sequences per device at fixed global tokens")
    parser.add_argument("--response-active-only", action="store_true",
                        help="Project only supervised labels for cold start and text distillation")
    parser.add_argument("--max-domain-drop", type=float, help="Maximum development accuracy drop per domain")
    parser.add_argument("--protect-first-answer", action="store_true",
                        help="Reject repair checkpoints that lose first-answer accuracy in any domain")
    parser.add_argument("--context-checks", type=Path, help="Pinned context curriculum checks as JSON")
    parser.add_argument("--stage-promotion", type=Path,
                        help="JSON checkpoint thresholds for BASE, indexer, CPT or context")
    parser.add_argument("--mid-budget", type=Path, help="Seven-stage supervised token floors and window estimates")
    parser.add_argument("--stage-budgets", type=Path, help="Global input, update or trajectory budgets by stage")
    parser.add_argument("--execution-mode", choices=("auto", "eager", "compile"),
                        help="Training model execution mode shared by all selected stages")
    for name in ("base", "mid", "sft"):
        parser.add_argument(f"--{name}-steps", type=int, help="RTX experiment steps per stage")
    parser.add_argument("--prepare", nargs=3, type=Path, metavar=("BASE", "DIALOGUE", "KDCONV"),
                        help="With --run, stage local sources via scripts.prepare_formal_data")
    teacher = parser.add_mutually_exclusive_group()
    teacher.add_argument("--qwen4-teacher", type=Path, metavar="PACK",
                         help=f"Verified Qwen4-35B-A3B text pack (default: {PACK})")
    teacher.add_argument("--distill", nargs=3, metavar=("TRAIN", "VALIDATION", "STEPS"),
                         help="Replace the default Qwen4 stage with another sequence teacher")
    teacher.add_argument("--no-teacher", action="store_true", help="Omit the additional sequence KD stage")
    parser.add_argument("--teacher-steps", type=int, help="Qwen4 KD updates (default: accepted training count)")
    parser.add_argument("--dpo", nargs=3, metavar=("TRAIN", "VALIDATION", "STEPS"))
    parser.add_argument("--exact-view", action="store_true",
                        help="With --stage-data or --run, deduplicate training rows in a resumable offline view")
    parser.add_argument("--session-isolation", action="store_true",
                        help="Guard compact prompts, full sessions and source IDs across all bound stages")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="Print resolved plan without loading data or using CUDA")
    action.add_argument("--dry-run", action="store_true", help="Resolve budgets and admission without loading data or training")
    action.add_argument("--check", action="store_true", help="Check plan and local data only (default)")
    action.add_argument("--preflight", action="store_true", help="Stage or reuse data, check formal admission and exit")
    action.add_argument("--stage-data", action="store_true",
                        help="Build or verify the disjoint Parquet view without training")
    action.add_argument("--run", action="store_true", help="Check GPU and inputs, then run the training cycle")
    options = parser.parse_args(argv)
    if options.full_sequence_backend and (options.family not in SM80_DEVICES or options.backbone not in (None, "dsa")):
        parser.error("--full-sequence-backend requires an A100/A800 DSA plan")
    if options.mid_budget and options.mid_steps is not None:
        parser.error("Choose --mid-budget or --mid-steps")
    if options.family in EXPERIMENTS and (options.shared_ampere_plan or options.backbone
            or options.base_microbatch is not None or options.sft_microbatch is not None):
        parser.error("Shared plans, backbone and microbatch overrides require A100 or A800")
    if options.teacher_steps is not None and (options.teacher_steps < 1 or options.distill or options.no_teacher):
        parser.error("--teacher-steps requires a Qwen4 teacher and a positive count")
    if options.exact_view and not (options.stage_data or options.run or options.preflight):
        parser.error("--exact-view requires --stage-data, --preflight or --run")
    if options.resume and not options.run:
        parser.error("--resume requires --run")
    if options.prepare and not options.run:
        parser.error("--prepare writes staged data and requires --run")
    for steps in (options.base_steps, options.mid_steps, options.sft_steps):
        if steps is not None and (options.family not in EXPERIMENTS or steps < 1):
            parser.error("Step overrides require an RTX experiment and positive values")
    admission = options.preflight or (options.run and options.training_ops is not None)
    missing = []
    try:
        config = None
        if options.training_ops or options.preflight:
            from nanochat.training_ops.runtime import read_config
            from nanochat.training_ops.admission import offline
            config = read_config(options.training_ops) if options.training_ops else {}
            offline(config)
            if config.get("experiment", {}).get("fixture", False):
                raise ValueError("Test fixtures cannot enter a formal training cycle")
            if "max_domain_drop" in config.get("evaluation", {}):
                if options.max_domain_drop is not None:
                    raise ValueError("Duplicate max_domain_drop")
                options.max_domain_drop = config["evaluation"]["max_domain_drop"]
            configured = config.get("sft", {}).get("recipe")
            if configured:
                if options.sft_local_recipe is not None:
                    raise ValueError("Supply the SFT recipe once, in the JSON or on the command line")
                options.sft_local_recipe = Path(configured)
        gpu = choose_device(options.family, options.gpu_model, live=options.run and not admission)
        spec = build_plan(options, gpu)
        if config is not None:
            spec["training_ops"] = config
            from nanochat.training_ops.admission import bind_mid_sources
            bind_mid_sources(spec["mid_training"], config.get("data_sources", {}))
        session_audit.configure(spec, options.session_isolation)
        root = Path(spec["run_dir"]).resolve()
        if options.resume and not (root / "plan.json").is_file():
            raise ValueError(f"No frozen cycle to resume in {root}")
        if admission and options.run and not options.resume and (root / "plan.json").exists():
            raise ValueError("Existing run. Supply --resume to continue the same plan")
        if options.dry_run:
            from scripts.mid_train import budget_summary
            print(json.dumps(budget_summary(spec), indent=2, allow_nan=False))
            return
        if options.plan:
            print(json.dumps(spec, indent=2, ensure_ascii=False, allow_nan=False))
            return
        if options.run and not admission and options.family not in EXPERIMENTS and not (root / "plan.json").exists():
            from scripts.mid_train import require_budget
            require_budget(spec)
        if options.prepare:
            from scripts.prepare_formal_data import prepare
            prepare(Path("data"), *options.prepare)
        if admission:
            from nanochat.training_ops.admission import missing_assets
            missing = missing_assets(spec)
            if missing:
                raise ValueError(f"Missing {len(missing)} local training assets")
        cases = check_inputs(spec)
        if options.run or options.stage_data or options.preflight:
            from scripts.text_inventory import bind_view, prepare_view
            view_options = {}
            if any("local_recipe" in s for s in spec["stages"]):
                old = root / "plan.json"
                if not old.exists() or parse_training_row(old.read_bytes()).get("parquet_view", {}).get(
                        "identity", {}).get("base_only"):
                    view_options["base_only"] = True
            if options.exact_view:
                from scripts.prepare_exact_view import prepare_exact_view
                view, manifest = prepare_exact_view(Path("data"), Path("outputs/text_data_exact"), cases, **view_options)
            else:
                view, manifest = prepare_view(Path("data"), Path("outputs/text_data"), cases, **view_options)
            bind_view(spec, view, manifest)
            if session_audit.enabled(spec):
                check_inputs(spec, check_parquet=False)
            if not admission:
                print(f"Verified {view} | {json.dumps(manifest['stats'])}", flush=True)
        if admission:
            from nanochat.training_ops.admission import preflight
            report = preflight(spec, device_check=lambda: choose_device(options.family, options.gpu_model, live=True))
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), flush=True)
            if report["status"] not in ("READY", "READY_WITH_WARNINGS"):
                raise SystemExit(2)
            if options.preflight:
                return
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError, OverflowError) as exc:
        if admission:
            reasons = [f"{type(exc).__name__}: {exc}"]
            if "spec" in locals() and "mid_training" in spec:
                from scripts.mid_train import budget_summary
                try:
                    if error := budget_summary(spec).get("mid_budget_error"):
                        reasons.append(error)
                except (ValueError, KeyError, TypeError) as problem:
                    reasons.append(str(problem))
            reasons.extend(f"{r['stage']}: {r['path']}" for r in missing)
            print(json.dumps(dict(status="BLOCKED", blockers=reasons, training_executed=False,
                                  missing_assets=missing), ensure_ascii=False))
            raise SystemExit(2) from exc
        parser.error(str(exc))
    chain = []
    for s in spec["stages"]:
        if s["mode"] == "sft":
            chain.extend(item["name"] for item in spec["mid_training"]["stages"])
        chain.append(s["mode"])
    print(f"{gpu} | {spec['run_dir']} | " + " -> ".join([*chain, "self_improve", "training_candidates"]), flush=True)
    if not options.run:
        if not options.stage_data:
            print("Parquet schema only. Use --stage-data to check prompt isolation before training.")
        print("Offline input checks passed. GPU, training and quality gates were not run.")
        return
    # Evaluation, training and inference read different environment defaults.
    keys = ("NANOCHAT_TRAIN_ATTENTION_BACKEND", "NANOCHAT_INFER_ATTENTION_BACKEND",
            "NANOCHAT_ATTENTION_BACKEND")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(dict.fromkeys(keys, launch_attention_backend(options, gpu)))
        if admission:
            from nanochat.training_ops.experiments import finish_reports
            training_cycle.run_cycle(spec, run_pipeline, evaluate_dev, GateRejected, admission=report,
                                     launch_args=argv)
            finish_reports(root, config)
        else:
            training_cycle.run_cycle(spec, run_pipeline, evaluate_dev, GateRejected)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    try:
        main()
    except GateRejected as error:
        raise SystemExit(f"Training stopped at a quality gate. {error}") from error
