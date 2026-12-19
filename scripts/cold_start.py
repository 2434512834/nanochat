"""Run a checked cold-start stage from an existing SFT checkpoint."""
import argparse
import json
from pathlib import Path

from filelock import FileLock

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.reasoning.tasks import check_cold
from scripts.stage_pipeline import run_pipeline
from scripts.training_cycle import publish


def run(source, root, stage):
    if stage["mode"] != "cold_start":
        raise ValueError("Expected a cold_start stage")
    import torch
    weights, _, meta, tok = load_checkpoint_with_tokenizer(source["dir"], source["step"], torch.device("cpu"))
    del weights
    if not meta.get("sft_resume"):
        raise ValueError("Cold start requires a saved SFT checkpoint")
    check_cold(stage, tok)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root/".cold.lock"), timeout=0):
        path = root/"pipeline.json"
        item = dict(stage, name="cold_start", mode="distill", output_dir=str(root/"model"))
        plan = dict(version=1, source=source, profile="formal", stages=[item])
        if path.exists() and json.loads(path.read_bytes()) != plan:
            raise ValueError("Cold-start plan changed")
        publish(path, plan)
        run_pipeline(path, on_promotion=lambda r: publish(root/"promoted.json", r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--source-step", required=True, type=int)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", type=Path, default=Path("runs/cold_start.stage.json"))
    args = parser.parse_args()
    run(dict(dir=args.source_dir, step=args.source_step), args.run_dir, json.loads(args.stage.read_bytes()))
