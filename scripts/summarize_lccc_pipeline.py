"""Summarize the fixed-source LCCC pipeline benchmark runs."""
import hashlib
import json
import os
import re
import statistics
from pathlib import Path

import torch
from nanochat.checkpoint_manager import load_checkpoint


def main() -> None:
    r = Path(os.environ["NANOCHAT_BASE_DIR"])
    summary = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "setup": "4 layers, width 256, batch 4 x 256, 50 warmup steps, 131072 evaluation budget",
        "subset": {"train": 200000, "val": 20000, "unused_train_placeholder": 128},
        "sustained_source": {"train": 6820506, "val": 20000},
        "groups": json.loads((r / "groups.json").read_text()),
        "snapshot": json.loads((r / "snapshot.json").read_text()),
        "h2d_us": json.loads((r / "h2d_us.json").read_text()),
        "sources": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (
            "scripts/base_train.py", "nanochat/optim.py", "nanochat/gpt.py", "nanochat/dataloader.py")},
        "runs": {},
    }
    for name in ("fixedraw", "fixedthree", "fixedahead", "fixedasync", "fixedtext", "sustained",
                 "repeatraw"):
        log = (r / f"{name}.log").read_text()
        data = json.loads((r / f"{name}.json").read_text())
        fetch = data.pop("fetch")[51:]
        speed, steps = re.search(r"Run steady-state throughput: ([\d,]+) tok/s . steps: (\d+)", log).groups()
        data.update(
            steady_tok_s=int(speed.replace(",", "")), measured_steps=int(steps),
            fetch_mean_ms=statistics.mean(fetch), fetch_p99_ms=statistics.quantiles(fetch, n=100)[98],
            data_init_s=float(re.search(r"data_init: ([\d.]+)s", log)[1]),
            validation_bpb=[float(v) for v in re.findall(r"Validation bpb: ([\d.]+)", log)],
            logged_loss=float(re.findall(r"\| loss: ([\d.]+)", log)[-1]),
        )
        if name != "sustained":
            weights, _, meta = load_checkpoint(r / "base_checkpoints" / name, 1500, "cpu")
            cursor = meta["dataloader"]["states"][0]["cursor"]
            if name == "fixedraw":
                base, first_cursor = weights, cursor
            data["same_cursor"] = cursor == first_cursor
            data["same_weights"] = weights.keys() == base.keys() and all(
                torch.equal(weights[k], base[k]) for k in weights)
        else:
            dt = [float(x) for x in re.findall(r"\| dt: ([\d.]+)ms", log)]
            data["step_count"] = len(dt)
            data["mean_ms_per_1000_after_warmup"] = [
                statistics.mean(dt[max(50, i):i + 1000]) for i in range(0, len(dt), 1000)]
        summary["runs"][name] = data
        print(name, speed, round(data["fetch_mean_ms"], 3), round(data["fetch_p99_ms"], 3),
              data["validation_bpb"][-1], data.get("same_weights"), data.get("same_cursor"))
    (r / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
