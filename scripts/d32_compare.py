"""Resume vs continuous D32 BASE. Only the two private replay copies are temporary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

from nanochat.checkpoint_manager import _verify_manifest_files


def digest(value):
    def compact(x):
        if isinstance(x, torch.Tensor):
            raw = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            return [str(x.dtype), list(x.shape), hashlib.sha256(raw).hexdigest()]
        raise TypeError(type(x))
    raw = json.dumps(value, default=compact, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def fingerprint(root, step):
    meta = json.loads((root / f"meta_{step:06d}.json").read_bytes())
    _verify_manifest_files(root, step, meta, optimizer_ranks=(0,))
    result = {}
    for key, name in (("model", f"model_{step:06d}.pt"), ("optimizer", f"optim_{step:06d}_rank0.pt")):
        payload = torch.load(root / name, mmap=True, weights_only=False, map_location="cpu")
        if payload.pop("checkpoint_id") != meta["checkpoint_id"]:
            raise ValueError(f"{key} checkpoint ID mismatch")
        result[key] = digest(payload)
        if key == "model":
            result["layers"] = {k: digest(v) for k, v in payload["model_state_dict"].items()}
        del payload
    for key in ("model_config_sha256", "tokenizer", "training_schedule", "dataloader",
                "training_policy", "validation_data_fingerprint", "precision_policy",
                "optimizer_lr_policy", "validation_details", "val_bpb", "step"):
        result[key] = digest(meta[key])
    result["loop"] = {k: digest(v) for k, v in meta["loop_state"].items() if k != "total_training_time"}
    updates = {}
    for path in root.glob("run_records/*/*/events.jsonl"):
        for line in path.read_text().splitlines():
            e = json.loads(line)
            if e["event"] == "update" and e["step"] <= step:
                if e["step"] in updates:
                    raise ValueError("Duplicate update")
                updates[e["step"]] = {k: e[k] for k in ("loss_nats_sum", "valid_targets", "lr_multiplier",
                                                        "learning_rates", "fp16_overflows", "nominal_tokens")}
    if sorted(updates) != list(range(1, step+1)):
        raise ValueError("Incomplete update record")
    result["updates"] = updates
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "data", "source", "scratch", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    tag = Path("base_checkpoints/d32-whole-m1-c4")
    for arm in ("resume", "continuous"):
        with tempfile.TemporaryDirectory(dir=args.scratch, prefix="d32-replay-") as tmp:
            root = Path(tmp)
            shutil.copytree(args.source / "tokenizer", root / "tokenizer")
            if arm == "resume":
                shutil.copytree(args.source / tag, root / tag)
            cmd = [sys.executable, "-m", "scripts.d32_preflight", str(args.plan),
                   "--data", str(args.data), "--resume=1" if arm == "resume" else "--continuous"]
            with (args.out / f"{arm}.log").open("x") as log:
                subprocess.run(cmd, env=dict(os.environ, NANOCHAT_BASE_DIR=tmp),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            summary = {str(i): fingerprint(root / tag, i) for i in (1, 2)}
            (args.out / f"{arm}.json").write_text(json.dumps(summary, sort_keys=True))
            if arm == "resume":
                saved = summary
            else:
                differences = {i: [k for k in entry if entry[k] != saved[i][k]] for i, entry in summary.items()}
                print(json.dumps(differences), flush=True)
                if any(differences.values()):
                    raise ValueError("D32 replay is not bitwise identical")


if __name__ == "__main__":
    main()
