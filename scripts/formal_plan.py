"""Compile a formal curriculum with explicit depth, attention and optional CPT expert sharding."""
import argparse
import json
from pathlib import Path

from scripts.model_scale import estimate
from scripts.training_cli import base_parser
from scripts.training_cycle import validate


def compile_recipe(depth, attention, ep, steps=None):
    if depth not in (16,24,32,40) or ep not in (0,2,4,8,16,32,64):
        raise ValueError("Expected supported depth and equal expert partitions")
    recipe = json.loads(Path("runs/formal_cycle.json").read_bytes())
    base = recipe["stages"][1]
    flags = [a for a in base["args"] if not a.startswith(("--depth=", "--model-type="))]
    flags.append(f"--depth={depth}")
    if attention == "csa2":
        flags = [a for a in flags if not a.startswith(("--attention=", "--dsa-"))]
        flags.extend(["--attention=csa2","--csa-learned-pool","--sparse-budget=128"])
        recipe["stages"] = [s for s in recipe["stages"] if s["mode"] != "indexer"]
    elif attention != "dsa":
        raise ValueError("Use dsa or csa2")
    if ep:
        flags.extend(["--model-type=moe","--experts=64","--expert-top-k=4","--shared-expert",
                      "--first-dense-layers=2",f"--expert-hidden-dim={depth*32}",
                      f"--expert-latent-dim={depth*32}","--router-bias-rate=0.001","--router-z-loss=0.001"])
        mid = json.loads(Path(recipe["mid_training"]).read_bytes())
        mid.update(processes=ep, runtime_args=["--parallel=data","--expert-parallel"])
        recipe["mid_training"] = mid
    else:
        flags.append("--model-type=dense")
    base["args"] = flags
    base["steps"] = steps if steps is not None else {16:20480,24:61440,32:131072,40:256000}[depth]
    recipe["run_dir"] = f"outputs/formal-d{depth}-{attention}-ep{ep}"
    validate(recipe)
    parsed = base_parser().parse_args([*flags, f"--num-iterations={base['steps']}"])
    stats = estimate(parsed, 32768)
    if ep:
        stats.update(cpt_experts_per_rank=parsed.experts//ep, cpt_processes=ep)
    return recipe, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--attention", choices=("dsa","csa2"), default="dsa")
    parser.add_argument("--cpt-ep", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    config, summary = compile_recipe(opts.depth, opts.attention, opts.cpt_ep, opts.steps)
    print(json.dumps(summary, indent=2))
    if opts.output:
        with opts.output.open("x", encoding="utf8") as stream:
            json.dump(config, stream, indent=2, ensure_ascii=False)
