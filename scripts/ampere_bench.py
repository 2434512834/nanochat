"""Offline, isolated Ampere BASE trials. Only the validation split is scored."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import resource
import statistics as stats
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from data.parquet.quality import sha256_file as digest
from nanochat.gpu_profiles.ampere_sm80 import DEFAULT_DSA_BACKEND, DSA_BACKENDS, SM80_DEVICES

ROOT = Path("outputs/a800_optimization")
MODES = (
    "check-gpu",
    "capacity",
    "benchmark",
    "autotune",
    "verify",
    "profile",
    "stability-test",
)
CASES = ("baseline", "compile", "ce", "graph", "projection", "norm", "whole", "dsa-full")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def switches(case, backbone):
    if case not in CASES:
        raise ValueError("Unsupported optimization combination")
    graph = case in ("graph", "projection", "norm", "whole")
    if graph and backbone == "dsa":
        raise ValueError("This DSA benchmark does not support graph capture")
    return {
        "cuda_graph": graph,
        "fused_ce": case == "ce",
        "compile_projection": case == "projection",
        "compile_rmsnorm": case == "norm",
    }


def dsa_backend(a, case):
    requested = getattr(a, "full_sequence_backend", None)
    paired = getattr(a, "case", None) == "dsa-full" or case == "dsa-full"
    if a.backbone != "dsa":
        if requested or paired:
            raise ValueError("DSA execution options require --backbone=dsa")
        return None
    if a.backend != "sdpa":
        raise ValueError("DSA requires --backend=sdpa")
    if paired:
        if requested:
            raise ValueError("--case=dsa-full owns both DSA backend settings")
        return "standard" if case == "baseline" else "torch"
    return requested or DEFAULT_DSA_BACKEND


def command(a, d, length, batch, case, steps, resume=None):
    if a.tokens % (length * batch):
        raise ValueError("Microbatch must divide the update budget")
    flags = switches(case, a.backbone)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.base_train",
        "--device-type=cuda",
        f"--gpu-model={a.gpu}",
        "--compute-dtype=bfloat16",
        "--embedding-precision=C",
        "--model-type=dense",
        f"--depth={d}",
        "--aspect-ratio=64",
        "--head-dim=128",
        f"--attention={a.backbone}",
        f"--attention-backend={a.backend}",
        "--fim-rate=0.1",
        "--ffn-activation=swiglu",
        "--ffn-align=128",
        "--ngram-buckets=0",
        "--lr-phases=[[0,0.05],[0.05,1],[0.7,1],[1,0.1]]",
        f"--max-seq-len={length}",
        f"--device-batch-size={batch}",
        f"--total-batch-size={a.tokens}",
        f"--num-iterations={steps}",
        "--model-seed=42",
        "--data-shuffle-seed=42",
        "--run=dummy",
        f"--dataset-path={a.data}",
        "--model-tag=trial",
        "--core-metric-every=-1",
        "--sample-every=-1",
        "--eval-final-only",
        f"--eval-tokens={a.tokens}",
        f"--eval-every={steps}",
        f"--timing-warmup-steps={a.warmup}",
        "--prefetch" if a.prefetch else "--no-prefetch",
    ]
    backend = dsa_backend(a, case)
    if backend:
        cmd.extend(
            ["--dsa-top-k=128", "--dsa-score-gap=4", f"--full-sequence-backend={backend}"]
        )
    if a.muon_chunk:
        cmd.append(f"--muon-update-chunk={a.muon_chunk}")
    if case == "whole":
        cmd.append("--compile-graph-model")
    if getattr(a, "deterministic", False) and a.backend == "fa2":
        cmd.append("--fa2-deterministic")
    if resume is not None:
        cmd.append(f"--resume-from-step={resume}")
    return cmd + [
        f"--{k.replace('_', '-')}={'on' if v else 'off'}" for k, v in flags.items()
    ]


def cv(values):
    return 100 * stats.pstdev(values) / stats.mean(values)


def check_execution(report, case, backbone, backend, events, *, expected_dsa=None, warmup_only=False):
    for key, expected in switches(case, backbone).items():
        actual = report["graph" if key == "cuda_graph" else key]
        if actual != expected:
            raise RuntimeError(f"{key} requested={expected}, runtime={actual}")
    if report["attention"] != backend:
        raise RuntimeError(f"Attention backend changed to {report['attention']}")
    if backbone == "dsa":
        if report.get("full_sequence_backend") != (expected_dsa or DEFAULT_DSA_BACKEND):
            raise RuntimeError("DSA execution policy changed")
        if case == "dsa-full" and report.get("dsa_full_at_max_len") is not True:
            raise RuntimeError("DSA shape exceeds the full-sequence limits")
    if report["graph"] and not events[-1]["graph_replays"] and not warmup_only:
        raise RuntimeError("No graph replay")
    if case in ("compile", "whole") and not any(e["compile_s"] for e in events):
        raise RuntimeError("No compilation observed")


def rank_candidates(rows, lengths, repeats):
    best = {}
    for length in lengths:
        choices = []
        for batch in {r["batch"] for r in rows if r["length"] == length}:
            trials = [r for r in rows if (r["length"], r["batch"]) == (length, batch)]
            if len(trials) != repeats or not all(
                r.get("safe") and r["cv"] <= 3 for r in trials
            ):
                continue
            rates = [r["effective_tps"] for r in trials]
            if cv(rates) <= 3:
                choices.append(
                    {
                        "batch": batch,
                        "accumulation": trials[0]["accumulation"],
                        "median_tps": stats.median(rates),
                        "cv_between": cv(rates),
                    }
                )
        best[str(length)] = max(choices, key=lambda r: r["median_tps"], default=None)
    return best


def summarize(events, warmup):
    sample = events[warmup:]
    if not sample or any(
        e["valid_targets"] <= 0
        or not math.isfinite(e["loss_nats_sum"])
        or e["graph_fallbacks"]
        for e in events
    ):
        raise ValueError("Invalid timing window, target count, loss or graph fallback")
    dt = sorted(e["step_seconds"] for e in sample)
    valid = sum(e["valid_targets"] for e in sample)
    rates = [e["valid_targets"] / e["step_seconds"] for e in sample]
    return dict(
        effective_tps=valid / sum(dt),
        input_tps=sum(e["nominal_tokens"] for e in sample) / sum(dt),
        median_tps=stats.median(rates),
        min_tps=min(rates),
        max_tps=max(rates),
        std_tps=stats.pstdev(rates),
        cv=cv(rates),
        mean_ms=1000 * stats.mean(dt),
        **{
            f"p{q}_ms": 1000 * dt[math.ceil(q * len(dt) / 100) - 1]
            for q in (50, 95, 99)
        },
        valid=valid,
        loss=events[-1]["loss_nats_sum"] / events[-1]["valid_targets"],
        cuda_ms=stats.mean(e["cuda_ms"] for e in sample),
        fetch_ms=stats.mean(e["fetch_ns"] for e in sample) / 1e6,
        compile_s=sum(e["compile_s"] for e in events),
        replays=events[-1]["graph_replays"],
        captures=events[-1]["graph_captures"],
    )


def trial(
    a, output, d, length, batch, case, steps, *, resume=None, pause=None, base=None
):
    output.mkdir()
    cmd = command(a, d, length, batch, case, steps, resume)
    if a.mode == "profile":
        cmd += [
            f"--train-profile-dir={output.resolve()}/profile",
            "--train-profile-steps=3",
        ]
    disable = case in ("baseline", "ce", "graph", "dsa-full")
    row = {
        "name": output.name,
        "case": case,
        "depth": d,
        "length": length,
        "batch": batch,
        "accumulation": a.tokens // (length * batch),
        "steps": steps,
    }
    with tempfile.TemporaryDirectory(dir=a.scratch) as temp:
        root = base or Path(temp)
        root.mkdir(exist_ok=True)
        if resume is None:
            (root / "tokenizer").symlink_to(
                a.tokenizer.resolve(), target_is_directory=True
            )
        env = dict(
            os.environ,
            NANOCHAT_BASE_DIR=str(root.resolve()),
            NANOCHAT_DTYPE="bfloat16",
            NANOCHAT_OFFLINE="1",
            WANDB_MODE="disabled",
            TORCH_COMPILE_DISABLE=str(int(disable)),
            NANOCHAT_MEASURE_CUDA="1",
            NANOCHAT_TRIAL_RESULT=str(output.resolve() / "result.json"),
            NANOCHAT_GRID_CHUNK=str(pause or (steps if a.muon_chunk else 0)),
            OMP_NUM_THREADS="1",
            NANOCHAT_AUDIT_TENSORS=str(int(a.mode == "verify")),
            NANOCHAT_STRICT_REPLAY=str(int(a.deterministic)),
        )
        if a.deterministic:
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        write(
            output / "command.json",
            {
                "argv": cmd,
                "env": {
                    k: v
                    for k, v in env.items()
                    if k
                    in (
                        "NANOCHAT_BASE_DIR",
                        "TORCH_COMPILE_DISABLE",
                        "NANOCHAT_MEASURE_CUDA",
                        "NANOCHAT_GRID_CHUNK",
                        "NANOCHAT_TRIAL_RESULT",
                        "NANOCHAT_DTYPE",
                        "OMP_NUM_THREADS",
                        "NANOCHAT_AUDIT_TENSORS",
                        "NANOCHAT_STRICT_REPLAY",
                        "CUBLAS_WORKSPACE_CONFIG",
                    )
                },
            },
        )
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.monotonic()
        with (output / "train.log").open("w") as log:
            proc = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False
            )
        row["wall_s"] = time.monotonic() - start
        used = resource.getrusage(resource.RUSAGE_CHILDREN)
        row["cpu_pct"] = (
            100
            * (used.ru_utime + used.ru_stime - usage.ru_utime - usage.ru_stime)
            / row["wall_s"]
        )
        log = (output / "train.log").read_text(errors="replace")
        if proc.returncode:
            row["status"] = "OOM" if "CUDA out of memory" in log else "ERROR"
            print(row, log[-550:], flush=True)
            if row["status"] != "OOM" or a.mode not in ("capacity", "autotune"):
                raise RuntimeError(str(output / "train.log"))
            return row
        records = [
            json.loads(line)
            for p in root.rglob("events.jsonl")
            for line in p.read_text().splitlines()
        ]
        events = sorted(
            (
                e
                for e in records
                if e["event"] == "update" and e["step"] > (resume or 0)
            ),
            key=lambda e: e["step"],
        )
        write(output / "updates.json", events)
        if len(events) != (pause or steps) - (resume or 0):
            raise RuntimeError("Missing updates")
        report = json.loads(re.search(r"GPU optimization: (.*)", log)[1])
        write(output / "runtime.json", report)
        for path in root.rglob("attention_preflight/*.json"):
            write(output / path.name, json.loads(path.read_bytes()))
        warmup_only = bool(report["graph"] and pause and len(events) * (a.tokens // (length * batch)) < 4
                           and not events[-1]["graph_replays"])
        check_execution(report, case, a.backbone, a.backend, events,
                        expected_dsa=dsa_backend(a, case), warmup_only=warmup_only)
        row["warmup_only"] = warmup_only
        if a.backbone == "dsa":
            row["full_sequence_backend"] = report["full_sequence_backend"]
            row["dsa_full_at_max_len"] = report["dsa_full_at_max_len"]
        if not any(
            g["update_ratio"] > 0 for g in events[0]["parameter_update_probe"]["groups"]
        ):
            raise RuntimeError("No sampled update")
        alloc, reserved = map(
            float,
            re.search(r"allocated: ([.\d]+)MiB \| reserved: ([.\d]+)MiB", log).groups(),
        )
        row.update(
            status="OK",
            allocated_mib=alloc,
            reserved_mib=reserved,
            safe=reserved <= (1 - a.reserve) * a.memory_mib,
            **summarize(events, a.warmup if a.mode != "verify" else 0),
        )
        if not pause:
            result = json.loads((output / "result.json").read_bytes())
            row.update(
                params=result["params"],
                bpb=result["bpb"],
                mfu_pct=100
                * result["estimated_flops"]
                / result["tokens"]
                * row["input_tps"]
                / 312e12,
            )
        print(row, flush=True)
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gpu", choices=SM80_DEVICES)
    modes = p.add_mutually_exclusive_group(required=True)
    for name in MODES:
        modes.add_argument("--" + name, dest="mode", action="store_const", const=name)
    p.add_argument(
        "--data", type=Path, default="/hy-tmp/datasets/LCCC-Base/parquet/lccc_base"
    )
    p.add_argument("--tokenizer", type=Path, default="/hy-tmp/lccc-bpe/tokenizer")
    p.add_argument("--scratch", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--length", type=int)
    p.add_argument("--depth", type=int)
    p.add_argument("--depths", type=int, nargs="+", default=[32, 36, 40, 44, 48])
    p.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096, 8192, 12288, 16384, 32768],
    )
    p.add_argument(
        "--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128]
    )
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--reserve", type=float, default=0.1)
    p.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--backbone", choices=("dsa", "gqa-4"))
    p.add_argument("--backend", choices=("sdpa", "fa2"), default="sdpa")
    p.add_argument("--full-sequence-backend", choices=DSA_BACKENDS,
                   help="DSA policy, or use --case=dsa-full to compare standard with torch")
    p.add_argument("--case", choices=CASES)
    p.add_argument(
        "--muon-chunk", type=int, default=0, help="Preflight only, at most two updates"
    )
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--warmup", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--repeats", type=int)
    a = p.parse_args()
    bench = a.mode == "benchmark"
    verifying = a.mode == "verify"
    if a.depth is None:
        a.depth = 8 if verifying else 32
    if a.length is None:
        a.length = 1024 if verifying else 2048
    if a.backbone is None:
        a.backbone = "gqa-4" if verifying else "dsa"
    if a.case is None:
        a.case = "ce" if bench or verifying else "baseline"
    try:
        dsa_backend(a, a.case)
    except ValueError as error:
        p.error(str(error))
    if a.case == "dsa-full" and not (bench or verifying):
        p.error("--case=dsa-full requires --benchmark or --verify")
    if a.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if verifying and a.case in ("baseline", "ce", "graph", "dsa-full"):
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if a.warmup is None:
        a.warmup = 100 if bench else 0 if a.mode in ("capacity", "verify") else 4
    if a.steps is None:
        a.steps = 100 if bench else 2 if a.mode == "capacity" else 6
    if a.repeats is None:
        a.repeats = 10 if bench else 1
    if (
        not 0 <= a.reserve < 1
        or a.warmup < 0
        or min(
            a.tokens,
            a.length,
            a.batch,
            a.depth,
            a.steps,
            a.repeats,
            *a.batches,
            *a.lengths,
            *a.depths,
        )
        < 1
    ):
        p.error("Invalid budget or dimensions")
    if a.muon_chunk and (
        a.muon_chunk < 2 or a.mode != "capacity" or a.warmup + a.steps > 2
    ):
        p.error("Chunked Muon requires --capacity and at most two updates")
    if bench and a.case == "baseline":
        p.error("Choose a different candidate for comparison against baseline")
    if a.mode == "verify" and a.case in ("whole", "compile"):
        p.error("The direct numerical audit does not support whole-model compilation")
    import torch

    if a.deterministic:
        torch.use_deterministic_algorithms(True)
    from data.parquet.quality import remaining_cross_split_count
    from nanochat.checkpoint_manager import tokenizer_sha256
    from nanochat.gpu_profiles.detect import resolve
    from nanochat.tokenizer import RustBPETokenizer

    prop = torch.cuda.get_device_properties(0)
    resolve(a.gpu, prop.name, (prop.major, prop.minor))
    a.memory_mib = prop.total_memory / 2**20
    if not torch.cuda.is_bf16_supported():
        p.error("Requires BF16")
    out = a.output or ROOT / (a.mode + "-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    for k in ("data", "tokenizer"):
        setattr(a, k, getattr(a, k).resolve())
    from nanochat.training_routes.admission import parse_training_row
    manifest_bytes = (a.data / "manifest.json").read_bytes()
    manifest = parse_training_row(manifest_bytes)
    if remaining_cross_split_count(manifest["quality_report"]["exact_duplicates"]) != 0:
        raise ValueError("Cross split duplicates")
    token = RustBPETokenizer.from_directory(a.tokenizer)
    fingerprint = hashlib.sha256(manifest_bytes)
    for split in ("train", "val", "test"):
        paths = sorted((a.data / split).rglob("*.parquet"))
        if not paths or [str(p.relative_to(a.data)) for p in paths] != sorted(
            manifest["splits"][split]["shards"]
        ):
            raise ValueError("Missing or extra shards")
        for path in paths:
            fingerprint.update(str(path.relative_to(a.data)).encode())
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    fingerprint.update(chunk)
    try:
        fa = importlib.metadata.version("flash-attn")
    except importlib.metadata.PackageNotFoundError:
        fa = None
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    env = {
        "gpu": prop.name,
        "sm": [prop.major, prop.minor],
        "memory_mib": a.memory_mib,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "triton": importlib.metadata.version("triton"),
        "flash_attn": fa,
        "python": sys.version,
        "data": fingerprint.hexdigest(),
        "tokenizer": tokenizer_sha256(token),
        "vocab": token.get_vocab_size(),
        "seed": 42,
        "commit": git.stdout.strip() or os.getenv("NANOCHAT_SOURCE_COMMIT"),
        "source": {
            str(f): digest(f)
            for root in ("nanochat", "scripts")
            for f in Path(root).rglob("*.py")
        },
    }
    write(out / "environment.json", env)
    write(
        out / "config.json",
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
    )
    print(out, {k: v for k, v in env.items() if k != "source"}, flush=True)
    if a.mode == "check-gpu":
        return
    if a.mode == "verify":
        from scripts.ampere_numeric import measure
        from scripts.ampere_verify import verify

        measure(a, out)
        return verify(a, out, trial)
    jobs = [(a.depth, a.length, a.batch, a.case, a.steps + a.warmup)]
    if a.mode == "capacity":
        jobs = [(d, *jobs[0][1:]) for d in a.depths]
    if a.mode == "autotune":
        jobs = [
            (a.depth, t, b, a.case, a.steps + a.warmup)
            for t in a.lengths
            for b in a.batches
            if a.tokens % (t * b) == 0
        ]
    if bench:
        jobs = [
            (a.depth, a.length, a.batch, c, a.steps + a.warmup)
            for c in ("baseline", a.case)
        ]
    if a.mode == "stability-test":
        jobs = [
            (a.depth, a.length, a.batch, a.case, n) for n in (100, 1000, 5000, 10000)
        ]
    if not jobs:
        p.error("No exact divisor for this budget")
    rows = []
    for i in range(a.repeats):
        for d, t, b, c, n in jobs[:: (-1 if i % 2 else 1)]:
            name = f"{i}-{c}-d{d}-t{t}-b{b}-n{n}"
            row = trial(a, out / name, d, t, b, c, n)
            rows.append(row)
            write(out / "results.json", rows)
            with (out / "metrics.csv").open("w", newline="") as f:
                table = csv.DictWriter(
                    f, fieldnames=sorted(set().union(*(r.keys() for r in rows)))
                )
                table.writeheader()
                table.writerows(rows)
    safe = [r for r in rows if r.get("safe")]
    if a.mode == "autotune":
        best = rank_candidates(rows, a.lengths, a.repeats)
        write(out / "best_config.json", best)
        if not any(best.values()):
            raise SystemExit("No stable microbatch within the memory margin")
    if bench:
        for i in range(a.repeats):
            left, right = rows[2 * i : 2 * i + 2]
            if left["valid"] != right["valid"] or left["params"] != right["params"]:
                raise RuntimeError("A/B supervision or model size mismatch")
        groups = {}
        for c in ("baseline", a.case):
            series = [r["effective_tps"] for r in rows if r["case"] == c]
            groups[c] = {
                "median": stats.median(series),
                "cv_pct": cv(series),
                "values": series,
            }
        write(out / "benchmark_summary.json", groups)
    if not safe:
        raise SystemExit("No run within the memory margin")


if __name__ == "__main__":
    main()
