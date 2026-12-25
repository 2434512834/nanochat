"""Offline single-device BASE restart regression. Only use newly allocated output paths."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import test_base_four_step_resume as fixture


def verify(root, steps, device, strict, backend, length):
    root.mkdir(parents=True, exist_ok=False)
    split = steps // 2
    hook = fixture._OBSERVE.replace("if step == 2 and", f"if step == {split} and")
    assert hook != fixture._OBSERVE or split == 2
    with pytest.MonkeyPatch.context() as mp:
        if length != 8:
            # Fixed, multi-document rows avoid thousands of tiny parquet reads per window.
            import pyarrow as pa
            import pyarrow.parquet as pq
            def long_shard(path, *, offset):
                path.parent.mkdir(parents=True)
                rows = [(f"record-{i+offset} " * 75) for i in range(32)]
                pq.write_table(pa.table({"text": rows}), path, row_group_size=4)
            mp.setattr(fixture.base, "_write_shard", long_shard)
        full, part, args = fixture._prepare(root, mp, hook)
        args[args.index("--max-seq-len=8")] = f"--max-seq-len={length}"
        args[args.index("--total-batch-size=16")] = f"--total-batch-size={2*length}"
        args[args.index("--eval-tokens=16")] = f"--eval-tokens={2*length}"
        args[0] = "--device-type=" + device
        args[args.index("--num-iterations=4")] = f"--num-iterations={steps}"
        args[args.index("--eval-every=2")] = f"--eval-every={split}"
        args.extend(("--compute-dtype=float32", "--cuda-graph=off"))
        if backend:
            args.remove("--attention=mha")
            args.remove("--attention-dropout=.2")
            args += ["--attention=dsa", f"--dsa-top-k={2 if length == 8 else 32}", "--dsa-score-gap=4",
                     "--full-sequence-backend=" + backend]
        def run(folder, start=0, stop=False):
            env = dict(os.environ, NANOCHAT_BASE_DIR=str(folder), NANOCHAT_OFFLINE="1",
                       NANOCHAT_STRICT_REPLAY=str(int(strict)), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                       OMP_NUM_THREADS="1", WANDB_MODE="disabled")
            env.pop("NANOCHAT_DTYPE", None)
            if stop:
                env["EXIT_AT_TWO"] = "1"
            flags = args + ([f"--resume-from-step={start}"] if start else [])
            path = root / f"{folder.name}-{start}.log"
            before = time.monotonic()
            with path.open("x") as log:
                print(flags, file=log, flush=True)
                p = subprocess.run([sys.executable, "-c", fixture.base._RUN_BASE, *flags],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            print(path, p.returncode, round(time.monotonic() - before, 3), flush=True)
            if p.returncode:
                raise RuntimeError(path.read_text()[-1800:])

        def ck(folder):
            return folder / "base_checkpoints/trajectory"

        run(full)
        run(part, stop=True)
        assert fixture.checkpoints.find_last_step(ck(part), purpose="resume") == split
        meta = json.loads((ck(part) / f"meta_{split:06d}.json").read_bytes())
        assert meta["optimization_run"]["status"] == "signal_stopped"
        run(part, split)
        eq = fixture._exact
        prev = None
        total = 0
        for step in range(1, steps + 1):
            a, b = [json.loads((d / f"observed-{step}.json").read_bytes()) for d in (full, part)]
            print("compare", step, flush=True)
            eq(a, b)
            assert a["step"] == step and a["valid_targets"] > 0 and len(a["consumed"]) == 2
            gs = [torch.load(d/f"observed-{step}.pt", weights_only=True, map_location="cpu") for d in (full, part)]
            eq(*gs)
            grads = [g for group in gs[0] for g in group if g is not None]
            norm = math.sqrt(math.fsum(g.double().square().sum().item() for g in grads))
            assert norm > 0 and math.isfinite(norm)
            left, right = [fixture.checkpoints.load_checkpoint_with_tokenizer(
                ck(d), step, torch.device("cpu"), load_optimizer=True) for d in (full, part)]
            eq(left[:2], right[:2])
            assert left[1]["state"]
            for record in (left[2], right[2]):
                probe = record["training_policy"]["attention_preflight"]
                assert probe.pop("file") and probe.pop("timestamp")
                assert (record["loop_state"]["torch_rng_states"][0]["cuda"] is not None) == (device == "cuda")
            for key in ("step", "training_schedule", "amp_scaler", "dataloader", "precision_policy",
                        "model_config", "training_policy", "optimizer_lr_policy", "optimizer_group_initial_lrs",
                        "validation_data_fingerprint", "tokenizer", "val_bpb"):
                eq(left[2][key], right[2][key])
            fixture.base._assert_trajectory_state(left[2], right[2])
            eq(fixture.checkpoints.tokenizer_sha256(left[3]), fixture.checkpoints.tokenizer_sha256(right[3]))
            weights = left[0]
            assert all(torch.isfinite(x).all() for x in weights.values())
            if prev is None:
                prev = torch.load(ck(full)/"model_000000.pt", weights_only=False,
                                  map_location="cpu")["model_state_dict"]
            delta = math.sqrt(math.fsum((weights[k].double()-prev[k].double()).square().sum().item()
                                        for k in weights))
            assert delta > 0 and math.isfinite(delta)
            total += a["valid_targets"]
            assert left[2]["loop_state"]["cumulative_data_metrics"]["supervised_tokens"] == total
            print(json.dumps(dict(step=step, supervised=total, loss=a["loss_nats_sum"]/a["valid_targets"],
                                  grad_norm=norm, delta=delta, lr=a["lr_multiplier"],
                                  bpb=left[2]["val_bpb"]), allow_nan=False))
            prev = weights
        print("PASS", device, steps, "strict" if strict else "ordinary", backend or "mha")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda","cpu"], required=True)
    p.add_argument("--steps", type=int, choices=[4,100], required=True)
    p.add_argument("--ordinary", action="store_true")
    p.add_argument("--dsa", choices=["torch", "dsa-block"])
    p.add_argument("--length", type=int, choices=[8, 4097], default=8)
    a = p.parse_args()
    if not __debug__ or any(k in os.environ for k in ("RANK","LOCAL_RANK","WORLD_SIZE")):
        p.error("Requires assertions and an unlaunched single process")
    if a.length != 8 and (not a.dsa or a.steps != 4):
        p.error("Boundary replay is a four-step DSA test")
    verify(a.out.resolve(), a.steps, a.device, not a.ordinary, a.dsa, a.length)
