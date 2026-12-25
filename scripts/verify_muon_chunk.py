"""Offline, time-bounded A800 Muon acceptance stages. No activation of production training."""

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts.ampere_bench import cv, write

MODES = (
    "preflight",
    "numerical",
    "memory",
    "consistency",
    "resume",
    "benchmark",
    "stability",
    "all",
)
CHUNKS = (0, 2, 4, 8, 16, 32, 64)


def rates(events, warmup):
    sample = events[warmup:]
    if not sample or any(e["valid"] <= 0 for e in events):
        raise ValueError("Invalid measurement window")
    seconds = sum(e["seconds"] for e in sample)
    speed = [e["tps"] for e in sample]
    return {
        "valid": sum(e["valid"] for e in sample),
        "effective_tps": sum(e["valid"] for e in sample) / seconds,
        "median": statistics.median(speed),
        "cv_pct": cv(speed),
        "mean": statistics.mean(speed),
        "min": min(speed),
        "max": max(speed),
        "std": statistics.pstdev(speed),
        "optimizer_pct": sum(e["optimizer_ms"] for e in sample) / (10 * seconds),
        "allocated_mib": max(e["allocated"] for e in events) / 2**20,
        "reserved_mib": max(e["reserved"] for e in events) / 2**20,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = p.add_mutually_exclusive_group(required=True)
    for name in MODES:
        modes.add_argument("--" + name, dest="mode", action="store_const", const=name)
    p.add_argument(
        "--budget",
        type=int,
        required=True,
        help="Maximum wall seconds for the whole audit",
    )
    p.add_argument("--chunk", type=int, choices=CHUNKS[1:], default=4)
    p.add_argument("--chunks", type=int, nargs="+", choices=CHUNKS, default=CHUNKS)
    p.add_argument("--steps", type=int)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--data", type=Path, default="/hy-tmp/datasets/LCCC-Base/parquet/lccc_base"
    )
    p.add_argument("--tokenizer", type=Path, default="/hy-tmp/lccc-bpe/tokenizer")
    p.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    a = p.parse_args()
    if (
        a.budget < 1
        or a.warmup < 0
        or a.repeats < 1
        or a.steps is not None
        and a.steps < 1
    ):
        p.error("Invalid measurement budget")
    if a.mode == "all" and a.steps is not None:
        p.error("Use the individual stages to change step counts")
    out = a.output or Path("outputs/muon_a800") / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + a.budget
    exe = [sys.executable, "-u", "-m"]
    env = dict(
        os.environ,
        NANOCHAT_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
        OMP_NUM_THREADS="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        NANOCHAT_DTYPE="bfloat16",
    )

    def run(label, cmd, compile_enabled=False):
        log = out / (label + ".log")
        argv = [str(x) for x in cmd]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("No GPU time remaining")
        print(label, f"{remaining:.0f}s remaining", flush=True)
        write(
            out / (label + "-command.json"),
            {"argv": argv, "compile_enabled": compile_enabled},
        )
        with log.open("x") as f:
            proc = subprocess.Popen(
                argv,
                env=dict(env, TORCH_COMPILE_DISABLE="0" if compile_enabled else "1"),
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = proc.wait(timeout=remaining)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        if code:
            raise RuntimeError(f"{label} exited {code}. See {log}")
        return log

    def enabled(name):
        return a.mode in ("all", name)

    paths = ["--data", a.data.resolve(), "--tokenizer", a.tokenizer.resolve()]
    plan = run("plan", [*exe, "scripts.launch_text", "a800", "--plan", "--no-teacher"])
    run(
        "device",
        [
            *exe,
            "scripts.ampere_bench",
            "a800",
            "--check-gpu",
            *paths,
            "--output",
            out / "device",
        ],
    )
    if enabled("numerical"):
        suite = [
            "tests/test_muon_chunk_oracle.py",
            "tests/test_d32_preflight.py",
            "tests/test_optimizer_numeric_audit.py",
        ]
        for compile_enabled in (False, True):
            run(
                "compiled" if compile_enabled else "eager",
                [*exe, "pytest", "-qs", *suite],
                compile_enabled,
            )
        log = run(
            "dimensions",
            [*exe, "scripts.muon_stage_audit", plan, "--report", out / "stages.json"],
        )
        measurements = [
            json.loads(s)
            for s in log.read_text().splitlines()
            if s.startswith('{"shape"')
        ]
        if len(measurements) != 420 or not all(all(r["equal"]) for r in measurements):
            raise RuntimeError("Incomplete or nonidentical D32 group audit")
    with tempfile.TemporaryDirectory(dir=a.scratch) as scratch:
        common = ["--plan", plan, "--scratch", scratch, *paths]
        if enabled("memory"):
            run(
                "capacity",
                [
                    *exe,
                    "scripts.muon_d32_audit",
                    *common,
                    "--output",
                    out / "capacity",
                    "--chunks",
                    *a.chunks,
                    "--budget",
                    max(1, int(deadline - time.monotonic())),
                ],
            )
            if any(
                json.loads(f.read_bytes())["status"] != "OK"
                for f in (out / "capacity").glob("*/result.json")
            ):
                raise RuntimeError("OOM in capacity stage")
        pair = [*exe, "scripts.muon_pair", *common]
        for stage, counts in (
            ("consistency", (12, 100, 500, 1000)),
            ("resume", (4, 12, 100, 1000)),
        ):
            if enabled(stage):
                for n in [a.steps] if a.steps else counts:
                    run(
                        f"{stage}-{n}",
                        [
                            *pair,
                            "--steps",
                            n,
                            "--chunk",
                            a.chunk,
                            *(["--resume"] if stage == "resume" else []),
                        ],
                    )
        # A separate bounded runner uses the D32 model and actual LCCC loader.
        # It never writes model weights or modifies the BASE preflight guard.
        for stage in ("benchmark", "stability"):
            if not enabled(stage):
                continue
            rows = []
            jobs = (
                [
                    (i, c, (a.steps or 100) + a.warmup, a.warmup)
                    for i in range(a.repeats)
                    for c in ((0, a.chunk) if i % 2 == 0 else (a.chunk, 0))
                ]
                if stage == "benchmark"
                else [
                    (i, a.chunk, n, 0)
                    for i, n in enumerate(
                        [a.steps] if a.steps else (100, 500, 1000, 5000, 10000)
                    )
                ]
            )
            for i, c, n, w in jobs:
                log = run(
                    f"{stage}-{i}-c{c}",
                    [*pair, "--single", "--steps", n, "--tokens", 262144, "--chunk", c],
                )
                events = [
                    json.loads(s)
                    for s in log.read_text().splitlines()
                    if s.startswith('{"step"')
                ]
                if len(events) != n:
                    raise RuntimeError("Missing update")
                row = {"run": i, "chunk": c, "steps": n, **rates(events, w)}
                if (
                    stage == "benchmark"
                    and len(rows) % 2
                    and rows[-1]["valid"] != row["valid"]
                ):
                    raise RuntimeError("Supervision mismatch")
                rows.append(row)
                with (out / (stage + ".csv")).open("w", newline="") as f:
                    table = csv.DictWriter(f, fieldnames=list(row))
                    table.writeheader()
                    table.writerows(rows)
            if stage == "benchmark":
                groups = {}
                for c in (0, a.chunk):
                    values = [r["effective_tps"] for r in rows if r["chunk"] == c]
                    groups[c] = {
                        "median": statistics.median(values),
                        "cv_pct": cv(values),
                    }
                write(out / "ab.json", groups)
    print("Completed requested diagnostics. Production settings unchanged.", flush=True)


if __name__ == "__main__":
    main()
