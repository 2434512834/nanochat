"""Compile a formal curriculum with explicit depth, attention and optional expert sharding across training stages."""
import argparse
import json
from pathlib import Path

from nanochat.training_routes.architecture import DEFAULTS, residual_options
from nanochat.training_routes.admission import parse_training_row
from scripts.model_scale import estimate
from scripts.training_cli import base_parser
from scripts.training_cycle import NATIVE, validate


def _configure_expert_parallel(recipe, base, flags, depth, ep):
    """Propagate expert sharding to each stage that supports it."""
    base["processes"] = ep
    flags.extend([
        "--expert-parallel", "--cuda-graph=off", "--compile-rmsnorm=off",
        "--compile-projection=off", "--grouped-gemm=off", "--moe-fusion=off",
        "--tune-gemm=off", "--moe", "--experts=64", "--expert-top-k=4",
        "--shared-expert", "--first-dense-layers=2", f"--expert-hidden-dim={depth*32}",
        f"--expert-latent-dim={depth*32}", "--router-bias-rate=0.001", "--router-z-loss=0.001",
    ])
    mid = recipe["mid_training"]
    parallel_args = ["--parallel=data", "--expert-parallel"]
    mid.update(processes=ep, runtime_args=[*mid.get("runtime_args", []), *parallel_args])
    recipe["self_improve"]["expert_processes"] = ep

    native_parallel_stages = {"cold_start", "joint", "agent"}
    for stage in recipe["stages"]:
        mode = stage["mode"]
        if mode in native_parallel_stages or mode in {"sft", "indexer"}:
            stage["processes"] = ep
        if mode == "sft":
            stage["args"].append("--expert-parallel")
        elif mode in native_parallel_stages:
            stage["args"].extend(parallel_args)


def compile_recipe(depth, attention, ep, steps=None, *, reviewed_mid=False, specialist_mid=False,
                   residual_mode=DEFAULTS["residual_mode"], residual_streams=DEFAULTS["residual_streams"],
                   residual_span=0, gated_residual=False, compute_dtype=None):
    if depth not in (16,24,32,40) or ep not in (0,2,4,8,16,32,64):
        raise ValueError("Expected supported depth and equal expert partitions")
    recipe = parse_training_row(Path("runs/formal_cycle.json").read_bytes())
    # Pass the exact policy we validate to run_cycle, even if the file is replaced.
    if isinstance(recipe.get("strict_policy"), str):
        recipe["strict_policy"] = parse_training_row(Path(recipe["strict_policy"]).read_bytes())
    if reviewed_mid and specialist_mid:
        raise ValueError("Choose one mid-training corpus")
    if compute_dtype not in (None, "bfloat16", "float32"):
        raise ValueError("Formal stages support bfloat16 or float32")
    if reviewed_mid or specialist_mid or ep or compute_dtype:
        data = Path(recipe["mid_training"]).read_text(encoding="utf-8")
        if reviewed_mid:
            data = data.replace("data/mid/", "data/mid_reviewed/")
        if specialist_mid:
            data = data.replace("data/mid/", "data/mid_specialist/")
        recipe["mid_training"] = parse_training_row(data)
    base = recipe["stages"][1]
    flags = [a for a in base["args"] if not a.startswith("--depth=") and a != "--moe"]
    flags.append(f"--depth={depth}")
    for key, value in (("residual_mode", residual_mode), ("residual_streams", residual_streams),
                       ("residual_span", residual_span)):
        if value != DEFAULTS[key]:
            flags.append(f"--{key.replace('_', '-')}={value}")
    if gated_residual:
        flags.append("--gated-residual")
    if attention in ("csa2", "gqa-4"):
        flags = [a for a in flags if not a.startswith(("--attention=", "--dsa-"))]
        flags.append(f"--attention={attention}")
        if attention == "csa2":
            flags.extend(["--csa-learned-pool","--sparse-budget=128"])
        recipe["stages"] = [s for s in recipe["stages"] if s["mode"] != "indexer"]
        recipe["stage_promotion"].pop("indexer")
    elif attention != "dsa":
        raise ValueError("Use dsa, gqa-4 or csa2")
    if ep:
        _configure_expert_parallel(recipe, base, flags, depth, ep)
    base["args"] = flags
    base["steps"] = steps if steps is not None else {16:20480,24:61440,32:131072,40:256000}[depth]
    recipe["run_dir"] = f"outputs/formal-d{depth}-{attention}-ep{ep}"
    if reviewed_mid:
        recipe["run_dir"] += "-reviewed"
    if specialist_mid:
        recipe["run_dir"] += "-specialist"
    if compute_dtype:
        dtype_arg = f"--compute-dtype={compute_dtype}"
        for stage in recipe["stages"]:
            if stage["mode"] == "indexer":
                stage["compute_dtype"] = compute_dtype
            elif stage["mode"] in NATIVE or stage["mode"] in {"base", "sft"}:
                stage.setdefault("args", []).append(dtype_arg)
        recipe["mid_training"].setdefault("runtime_args", []).append(dtype_arg)
        recipe["self_improve"]["compute_dtype"] = compute_dtype
        recipe["run_dir"] += f"-{compute_dtype}"
    validate(recipe)
    parsed = base_parser().parse_args([*flags, f"--num-iterations={base['steps']}"])
    stats = estimate(parsed, 32768)
    if ep:
        stats.update(cpt_experts_per_rank=parsed.experts//ep, cpt_processes=ep)
    return recipe, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--attention", choices=("dsa","csa2","gqa-4"), default="dsa")
    parser.add_argument("--cpt-ep", "--expert-processes", type=int, default=0)
    parser.add_argument("--specialist-mid", action="store_true")
    parser.add_argument("--reviewed-mid", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--compute-dtype", choices=("bfloat16", "float32"),
                        help="Set compute precision for every training stage in the generated recipe")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mid-budget", type=Path)
    parser.add_argument("--sft-local-recipe", "--sft-sampling-recipe", type=Path,
                        help="Frozen local-sft-v1 file for exactly one SFT epoch")
    parser.add_argument("--conditional-embedding", action="store_true",
                        help="Enable four-level compression embeddings in the local SFT epoch")
    residual_options(parser)
    opts = parser.parse_args()
    if opts.conditional_embedding and not opts.sft_local_recipe:
        parser.error("--conditional-embedding requires --sft-local-recipe")
    config, summary = compile_recipe(
        opts.depth, opts.attention, opts.cpt_ep, opts.steps,
        reviewed_mid=opts.reviewed_mid, specialist_mid=opts.specialist_mid,
        residual_mode=opts.residual_mode, residual_streams=opts.residual_streams,
        residual_span=opts.residual_span, gated_residual=opts.gated_residual,
        compute_dtype=opts.compute_dtype,
    )
    if opts.mid_budget:
        from scripts.mid_train import apply_budget
        mid = config["mid_training"]
        if isinstance(mid, str):
            mid = parse_training_row(Path(mid).read_bytes())
        config["mid_training"] = apply_budget(mid, parse_training_row(opts.mid_budget.read_bytes()))
    if opts.sft_local_recipe:
        from scripts.sft_cycle import bind
        if isinstance(config["mid_training"], str):
            config["mid_training"] = parse_training_row(Path(config["mid_training"]).read_bytes())
        bind(next(s for s in config["stages"] if s["mode"] == "sft"), opts.sft_local_recipe,
             conditional_embedding=opts.conditional_embedding)
        if opts.conditional_embedding:
            config["run_dir"] += "-conditional"
            summary["conditional_embedding"] = True
        validate(config)
    print(json.dumps(summary, indent=2))
    if opts.output:
        with opts.output.open("x", encoding="utf8") as stream:
            json.dump(config, stream, indent=2, ensure_ascii=False)
