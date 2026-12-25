"""A800 two-update D32 acceptance. Uses the ordinary BASE guard, loader and checkpoints."""

import argparse
import itertools
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def worker(directory):
    import torch

    from nanochat.gpt import GPT
    from nanochat.optim import MuonAdamW

    events = []
    phase_log = (directory / "phases.jsonl").open("x")

    def emit(**values):
        print(json.dumps(values), file=phase_log, flush=True)

    def memory(name):
        free, total = torch.cuda.mem_get_info()
        emit(
            phase=name,
            at=time.time(),
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            max_allocated=torch.cuda.max_memory_allocated(),
            max_reserved=torch.cuda.max_memory_reserved(),
            free=free,
            total=total,
        )

    def record(label):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append((label, event))

    original_forward = GPT.forward
    original_backward = torch.autograd.backward
    original_step = MuonAdamW.step
    original_setup = GPT.setup_optimizer
    step = micros = 0

    def setup(model, *args, **kwargs):
        memory("weights")
        optimizer = original_setup(model, *args, **kwargs)
        memory("optimizer_created")
        return optimizer

    def forward(model, *args, **kwargs):
        nonlocal micros
        if not torch.is_grad_enabled() or not model.training:
            if micros == 0:
                memory("validation")
                micros = -1
            return original_forward(model, *args, **kwargs)
        micros = max(0, micros) + 1
        record("forward")
        output = original_forward(model, *args, **kwargs)
        record("end")
        if micros == 1:
            memory("first_forward")
        return output

    def backward(*args, **kwargs):
        record("backward")
        result = original_backward(*args, **kwargs)
        record("end")
        if micros == 1:
            memory("first_backward")
        return result

    def update(opt, *args, **kwargs):
        nonlocal micros, step
        memory("before_update")
        record("optimizer")
        result = original_step(opt, *args, **kwargs)
        record("end")
        events[-1][1].synchronize()
        step += 1
        times = {
            key: sum(
                a.elapsed_time(b)
                for (name, a), (_, b) in itertools.pairwise(events)
                if name == key
            )
            for key in ("forward", "backward", "optimizer")
        }
        emit(phase="cuda_ms", step=step, micros=micros, **times)
        events.clear()
        micros = 0
        memory("updated")
        return result

    GPT.setup_optimizer = setup
    GPT.forward = forward
    torch.autograd.backward = backward
    MuonAdamW.step = update
    sys.argv = [
        "scripts.base_train",
        *json.loads((directory / "flags.json").read_text()),
    ]
    try:
        runpy.run_module("scripts.base_train", run_name="__main__")
    finally:
        memory("exit")
        phase_log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--chunks", nargs="+", type=int, default=[0, 4, 2, 8, 16, 32, 64]
    )
    parser.add_argument(
        "--data", type=Path, default="/hy-tmp/datasets/LCCC-Base/parquet/lccc_base"
    )
    parser.add_argument("--tokenizer", type=Path, default="/hy-tmp/lccc-bpe/tokenizer")
    parser.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--micro", type=int, default=1, choices=(1, 2, 4, 8))
    parser.add_argument("--tokens", type=int, default=262144)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.tokens <= 0 or args.tokens % (2048 * args.micro) or args.budget <= 0:
        parser.error("Invalid timing or token budget")
    from nanochat.checkpoint_manager import tokenizer_sha256
    from nanochat.tokenizer import RustBPETokenizer
    from scripts.ampere_bench import write
    from scripts.d32_preflight import resolve

    tok = RustBPETokenizer.from_directory(args.tokenizer)
    model, stage = resolve(json.loads(args.plan.read_bytes()), tok.get_vocab_size())
    if "--gpu-model=a800" not in stage["args"]:
        parser.error("Generate the A800 plan with --plan --no-teacher")
    print(model.config, model.num_scaling_params(), flush=True)
    flags = [
        s
        for s in stage["args"]
        if not s.startswith(
            (
                "--dataset-path=",
                "--eval-every=",
                "--eval-tokens=",
                "--device-batch-size=",
                "--total-batch-size=",
            )
        )
    ]
    flags += [
        f"--num-iterations={stage['steps']}",
        f"--dataset-path={args.data.resolve()}",
        "--model-tag=trial",
        f"--device-batch-size={args.micro}",
        f"--total-batch-size={args.tokens}",
        "--model-seed=42",
        "--data-shuffle-seed=42",
        "--run=dummy",
        "--eval-every=2",
        f"--eval-tokens={2048 * args.micro}",
        "--full-sequence-backend=torch",
        "--prefetch",
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.budget
    for i, chunk in enumerate(args.chunks):
        with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
            root = Path(tmp)
            (root / "tokenizer").symlink_to(args.tokenizer.resolve())
            for leg in ("first", "resume") if args.resume else ("full",):
                folder = args.output / f"{i}-c{chunk}-{leg}"
                folder.mkdir()
                env = dict(
                    os.environ,
                    NANOCHAT_GRID_CHUNK="1" if args.resume else "2",
                    NANOCHAT_BASE_DIR=tmp,
                    NANOCHAT_TRIAL_RESULT=str(folder.resolve() / "trial"),
                    NANOCHAT_TOKENIZER_SHA256=tokenizer_sha256(tok),
                    NANOCHAT_DTYPE="bfloat16",
                    NANOCHAT_MEASURE_CUDA="1",
                    TORCH_COMPILE_DISABLE="1",
                    WANDB_MODE="disabled",
                    NANOCHAT_OFFLINE="1",
                    HF_HUB_OFFLINE="1",
                )
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.muon_d32_audit",
                    "_worker",
                    str(folder),
                ]
                write(
                    folder / "flags.json",
                    flags
                    + [f"--muon-update-chunk={chunk}"]
                    + (["--resume-from-step=1"] if leg == "resume" else []),
                )
                start = time.monotonic()
                if start >= deadline:
                    raise SystemExit("Budget exhausted")
                with (folder / "train.log").open("x") as f:
                    proc = subprocess.run(
                        command,
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        timeout=deadline - start,
                        check=False,
                    )
                log = (folder / "train.log").read_text(errors="replace")
                if proc.returncode:
                    if "CUDA out of memory" in log:
                        write(folder / "result.json", {"status": "OOM", "chunk": chunk})
                        break
                    raise RuntimeError(log[-1200:])
                rows = [
                    json.loads(line)
                    for p in root.rglob("events.jsonl")
                    for line in p.read_text().splitlines()
                ]
                updates = [
                    e
                    for e in rows
                    if e["event"] == "update" and e["step"] > (1 if leg == "resume" else 0)
                ]
                updates.sort(key=lambda e: e["step"])
                write(folder / "updates.json", updates)
                n = 1 if leg == "first" else 2
                if len(updates) != (1 if args.resume else 2) or any(
                    e["valid_targets"] <= 0 for e in updates
                ):
                    raise RuntimeError("Missing updates")
                from nanochat.checkpoint_manager import _verify_manifest_files

                ckpt = root / "base_checkpoints/trial"
                meta = json.loads((ckpt / f"meta_{n:06}.json").read_text())
                _verify_manifest_files(ckpt, n, meta, optimizer_ranks=(0,))
                write(
                    folder / "result.json",
                    {
                        "status": "OK",
                        "chunk": chunk,
                        "bpb": meta["val_bpb"],
                        "elapsed": time.monotonic() - start,
                        "stats": updates[-1]["optimizer_stats"],
                    },
                )
                print(folder, updates[-1]["step_seconds"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(Path(sys.argv[2]))
    else:
        main()
