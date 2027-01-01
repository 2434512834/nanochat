"""Plan an offline Chinese Agent curriculum. Only --run starts training or evaluation."""

import argparse
import json
from pathlib import Path
import subprocess

from filelock import FileLock

from nanochat.agent.inference import offline
from nanochat.agent.pipeline import STAGES, compile_plan, encode_json


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/training/agent_tool_smoke.json"))
    parser.add_argument("--profile", choices=["cpu", "4060ti", "3090", "a800"])
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--source-step", type=int)
    parser.add_argument("--base-stage", type=Path, help="Local BASE recipe, existing tokenizer required")
    parser.add_argument("--stages", choices=STAGES, nargs="+")
    parser.add_argument("--data", type=Path, default=Path("data/agent_generated"))
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--kd-data", type=Path, help="Verified local teacher/student pack for agent_kd")
    parser.add_argument("--general-train", type=Path)
    parser.add_argument("--general-dev", type=Path)
    parser.add_argument("--general-task", nargs=2, action="append", metavar=("NAME", "TRAIN"))
    parser.add_argument("--general-suite", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Read inputs and print plan only (default)")
    action.add_argument("--run", action="store_true", help="Execute the selected local stages")
    parser.add_argument("--resume", action="store_true", help="Reuse only an identical published plan")
    args = parser.parse_args(argv)
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    return args


def freeze(path, raw, resume):
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {path}")
    if path.exists():
        if not resume or path.read_bytes() != raw:
            raise ValueError(f"Existing Agent plan or resource differs at {path}")
    else:
        if resume:
            raise ValueError(f"Incomplete frozen plan at {path}")
        # Link a completed file without replacing a concurrent publication.
        from tempfile import TemporaryDirectory
        import os
        with TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder)/"data"
            temp.write_bytes(raw)
            os.link(temp, path)


def main(argv=None):
    args = options(argv)
    offline()
    plan, extras, preview = compile_plan(args)
    print(json.dumps(preview, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    if not args.run:
        return
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root/".agent-pipeline.lock"), timeout=0):
        if not args.resume and any(p.name != ".agent-pipeline.lock" for p in root.iterdir()):
            raise FileExistsError("Choose an empty output directory or resume the frozen plan")
        manifest = root/"pipeline.json"
        for path, raw in extras.items():
            freeze(path, raw, args.resume)
        freeze(manifest, encode_json(plan), args.resume)
        freeze(root/"plan.json", encode_json(preview), args.resume)
        if preview["base"]:
            from scripts.training_cycle import base_directory, train_direct
            recipe = preview["base"]
            output = Path(plan["source"]["dir"])
            if not args.resume and output.exists():
                raise FileExistsError(f"Existing BASE output: {output}")
            with base_directory(Path(recipe["base_dir"]).resolve()):
                train_direct(dict(mode="base", steps=recipe["steps"], args=recipe["args"]), output, {})
        if plan["stages"]:
            from scripts.stage_pipeline import run_pipeline
            run_pipeline(manifest)
        for command in preview["evaluations"]:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
