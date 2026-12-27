"""Run and aggregate independent single-GPU training trials."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys


LENGTHS = (512, 1024, 2048, 4096, 8192, 12288, 16384, 32768, 65536)
LENGTH_CHOICES = tuple(sorted((*LENGTHS, 3072, 6144, 24576)))
BACKENDS = {"mha": ("math", "auto", "flash", "efficient", "cudnn", "fa2-torch",
                    "fa2", "fa3", "chunked", "merged-graph"),
            "kda": ("scan", "chunk", "torch", "fla")}
OPTIONS = {"plain": (), "ce": ("--fused-ce",), "projection": ("--projection",),
           "norm": ("--norm",), "graph": ("--graph",), "compile": ("--compile-model",),
           "graph-ce": ("--graph", "--fused-ce"),
           "all": ("--graph", "--fused-ce", "--norm", "--projection"),
           "recompute": ("--recompute", "block"), "unfused-gate": ("--unfused-gate",),
           "save-activations": ("--save-activations",), "kda-chunk32": ("--kda-chunk-size", "32"),
           "kda-recompute": ("--kda-recompute",), "kda-pack-qkv": ("--kda-pack-qkv",),
           "unfused-swiglu": ("--unfused-swiglu",), "eager-optimizer": ("--eager-optimizer",),
           "fuse-qkv": ("--fuse-qkv",),
           "long-memory": ("--fused-ce", "--loss-chunk-size", "2048", "--recompute", "block")}


def configurations(args):
    if args.mode == "smoke":
        for arch, backend in (("mha", "auto"), ("kda", "fla"), ("mha", "fa2"), ("kda", "chunk")):
            for documents in (False, True):
                yield arch, backend, 512, 1, "plain", 1408, "gate-doc" if documents else "gate", 0
        for arch, backend in (("mha", "fa2"), ("kda", "fla"), ("gdn", "fla"), ("kda+mha", "auto")):
            yield arch, backend, 512, 1, "plain", 1408, "profile", 0
        for length in (512, 2048, 8192, 12288, 32768, 65536):
            for arch, backend in (("mha", "fa2"), ("kda", "fla")):
                yield arch, backend, length, 1, "plain", 1408, "resident", 0
        for arch, backend, ffn in (("mha", "fa2", 1756), ("kda", "fla", 1408)):
            yield arch, backend, 512, 1, "plain", ffn, "matched", 0
            if args.dataset:
                yield arch, backend, 512, 1, "plain", ffn, "loader", 0
    elif args.mode == "ablate":
        for arch, backends in BACKENDS.items():
            for backend in backends:
                yield arch, backend, 512, 1, "plain", 1408, "gate", 0
                yield arch, backend, 512, 1, "plain", 1408, "resident", 0
            backend = "fa2" if arch == "mha" else "fla"
            for option in OPTIONS:
                if arch == "mha" and option in ("unfused-gate", "save-activations",
                                                "kda-chunk32", "kda-recompute", "kda-pack-qkv"):
                    continue
                if arch == "kda" and option == "fuse-qkv":
                    continue
                if option != "plain":
                    yield arch, backend, 512, 1, option, 1408, "gate", 0
                    yield arch, backend, 512, 1, option, 1408, "resident", 0
    elif args.mode == "verify":
        for arch, backend, options in (
            ("mha", "fa2", ("plain", "graph", "ce")),
            ("kda", "fla", ("plain", "kda-chunk32", "kda-recompute", "kda-pack-qkv", "graph", "ce")),
        ):
            for option in options:
                yield arch, backend, 512, 1, option, 1408, "gate", 0
                yield arch, backend, 512, 1, option, 1408, "resident", 0
                if option == "plain":
                    yield arch, backend, 512, 1, option, 1408, "gate-doc", 0
                    for length in (8192, 12288):
                        yield arch, backend, length, 1, option, 1408, "resident", 0
    elif args.mode in ("screen", "gates"):
        for length in args.lengths:
            for batch in args.batches:
                for arch, backend, option in (("mha", args.mha_backend, args.mha_option),
                                               ("kda", args.kda_backend, args.kda_option)):
                    if args.mode == "gates":
                        yield arch, backend, length, batch, option, 1408, "gate", 0
                        if option not in ("graph", "graph-ce", "all"):
                            yield arch, backend, length, batch, option, 1408, "gate-doc", 0
                    else:
                        yield arch, backend, length, batch, option, 1408, "resident", 0
    else:
        candidates = list(read_rows(args.screen))
        accepted = {gate_key(row) for row in read_rows(args.gates)
                    if row.get("numerics", {}).get("accepted") and not row["arguments"]["documents"]
                    and not row["arguments"].get("reference_backend")
                    and row["numerics"]["length"] == row["arguments"]["length"]}
        eligible = [row for row in candidates if row["status"] == "ok" and gate_key(row) in accepted
                    and row["arguments"]["seed"] == args.seed and row["arguments"]["accum"] == 1
                    and row["peak_reserved_mib"] * 2**20 <= row["runtime"]["memory_bytes"]]
        paired_arches = {}
        for row in eligible:
            paired_arches.setdefault(gate_key(row)[3:], set()).add(row["arguments"]["arch"])
        eligible = [row for row in eligible if paired_arches[gate_key(row)[3:]] == {"mha", "kda"}]
        if not eligible:
            raise ValueError("Formal timing needs both architectures to pass full-context numerical gates at the same shape")
        for row in eligible:
            c = row["arguments"]
            for repeat in range(10):
                yield c["arch"], c["backend"], c["length"], c["batch"], row["option"], c["ffn"], "resident", repeat
                if args.dataset:
                    yield c["arch"], c["backend"], c["length"], c["batch"], row["option"], c["ffn"], "loader", repeat


def read_rows(directory):
    for path in sorted(directory.glob("trial-*.json")):
        if not path.name.endswith(".trace.json"):
            yield json.loads(path.read_text(encoding="utf-8"))


def gate_key(row):
    a = row["arguments"]
    return a["arch"], a["backend"], row["option"], a["ffn"], a["length"], a["batch"], a["seed"], a["accum"]


def summarize(directory):
    rows = list(read_rows(directory))
    (directory / "measurements.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    fields = ("arch", "backend", "length", "batch", "ffn", "mode", "option", "repeat",
              "status", "wall_tokens_s", "effective_tokens_s", "cuda_span_tokens_s", "p50_step_ms",
              "p95_step_ms", "peak_allocated_mib", "peak_reserved_mib", "parameters", "tokens_per_update",
              "graph_replays", "graph_fallbacks", "error")
    with (directory / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row["arguments"] | row)
    groups = {}
    for row in rows:
        if row["status"] != "ok":
            continue
        a = row["arguments"]
        key = (row["mode"], a["arch"], a["backend"], a["length"], a["batch"], a["ffn"], row["option"])
        groups.setdefault(key, []).append(row["wall_tokens_s"])
    summary = []
    for key, values in sorted(groups.items()):
        mean = statistics.mean(values)
        deviation = statistics.stdev(values) if len(values) > 1 else None
        summary.append(dict(zip(("mode", "arch", "backend", "length", "batch", "ffn", "option"), key),
                            n=len(values), mean=mean, sd=deviation, cv=deviation / mean if deviation else deviation,
                            minimum=min(values), maximum=max(values)))
    (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pair_rows = []
    for mode, length, ffn in sorted({(r["mode"], r["length"], r["ffn"]) for r in summary}):
        candidates = [r for r in summary if (r["mode"], r["length"], r["ffn"]) == (mode, length, ffn)]
        for batch in (1, 2, 4, 8, None):
            winners = {arch: max((r for r in candidates if r["arch"] == arch
                                  and (batch is None or r["batch"] == batch)),
                                 key=lambda r: r["mean"], default=None) for arch in ("mha", "kda")}
            if all(winners.values()):
                pair_rows.append(dict(mode=mode, length=length, ffn=ffn, same_batch=batch,
                                      comparison="best_observed" if batch is None else "fixed_batch",
                                      kda_over_mha=winners["kda"]["mean"] / winners["mha"]["mean"], **winners))
    (directory / "comparisons.json").write_text(json.dumps(pair_rows, indent=2), encoding="utf-8")
    chart(directory, summary)


def chart(directory, summary):
    series = {}
    for row in summary:
        if row["mode"] == "resident" and row["arch"] in ("kda", "mha") and row["ffn"] == 1408:
            series.setdefault(row["arch"], {}).setdefault(row["length"], []).append(row["mean"])
    if not series:
        return
    scale = max(value for arm in series.values() for values in arm.values() for value in values)
    lengths = sorted({length for arm in series.values() for length in arm})
    x = {length: 70 + 576 * index / max(1, len(lengths) - 1) for index, length in enumerate(lengths)}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="740" height="400" viewBox="0 0 740 400">',
           '<rect width="740" height="400" fill="white"/>',
           '<text x="70" y="25" font-size="16">Screening throughput (resident tokens/s)</text>',
           '<path d="M70 42 V345 H680" fill="none" stroke="#555"/>']
    for fraction in (0, .25, .5, .75, 1):
        svg.append(f'<text x="4" y="{345 - 290 * fraction:.0f}" font-size="11">{scale * fraction:.0f}</text>')
    for length in lengths:
        svg.append(f'<text x="{x[length]:.2f}" y="368" text-anchor="middle" font-size="11">{length}</text>')
    for index, (arch, arm) in enumerate(sorted(series.items())):
        color = {"kda": "#005c9a", "mha": "#b43b1e"}[arch]
        coordinates = [(x[k], 345 - 290 * max(v) / scale) for k, v in sorted(arm.items())]
        points = " ".join(f"{cx},{cy:.2f}" for cx, cy in coordinates)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        svg.extend(f'<circle cx="{cx}" cy="{cy:.2f}" r="4" fill="{color}"/>' for cx, cy in coordinates)
        svg.append(f'<text x="{565 + index * 70}" y="25" fill="{color}" font-size="13">{arch.upper()}</text>')
    (directory / "throughput.svg").write_text("\n".join([*svg, "</svg>"]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", required=True,
                        choices=("smoke", "verify", "ablate", "gates", "screen", "formal", "summarize"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--gates", type=Path)
    parser.add_argument("--mha-backend", default="fa2", choices=BACKENDS["mha"])
    parser.add_argument("--kda-backend", default="fla", choices=BACKENDS["kda"])
    parser.add_argument("--mha-option", default="plain", choices=OPTIONS)
    parser.add_argument("--kda-option", default="plain", choices=OPTIONS)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--order-seed", type=int, default=42)
    parser.add_argument("--lengths", nargs="+", type=int, choices=LENGTH_CHOICES, default=LENGTHS)
    parser.add_argument("--batches", nargs="+", type=int, choices=(1, 2, 4, 8), default=(1, 2, 4, 8))
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize(args.out)
        return
    if args.mode == "formal" and not (args.screen and args.gates):
        parser.error("Formal timing requires --screen and --gates")
    if bool(args.dataset) != bool(args.tokenizer):
        parser.error("--dataset and --tokenizer are required together")
    jobs = list(configurations(args))
    rng = random.Random(args.order_seed)
    if args.mode == "formal":
        pairs = {}
        for job in jobs:
            pairs.setdefault((job[2], job[3], job[5], job[6], job[7]), []).append(job)
        ordered = list(pairs.values())
        rng.shuffle(ordered)
        for pair in ordered:
            rng.shuffle(pair)
        jobs = [job for pair in ordered for job in pair]
    else:
        rng.shuffle(jobs)
    if args.mode in ("ablate", "smoke", "verify"):
        jobs.sort(key=lambda job: not job[6].startswith("gate"))
    env = dict(os.environ, NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1")
    env.setdefault("TRITON_PRINT_AUTOTUNING", "1")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "launcher.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    numerical_gates = {}
    for i, (arch, backend, length, batch, option, ffn, mode, repeat) in enumerate(jobs):
        out = args.out / f"trial-{i:04d}-{arch}-{backend}-{length}-{batch}-{option}-{mode}.json"
        diagnostic_key = arch, backend, batch, option, ffn
        if (args.mode in ("ablate", "verify") and mode == "resident"
                and not numerical_gates.get(diagnostic_key)):
            row = dict(arguments=dict(arch=arch, backend=backend, length=length, batch=batch, ffn=ffn),
                       mode=mode, option=option, repeat=repeat, status="gate_rejected",
                       error="Matching continuous numerical gate did not pass")
            out.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(out.stem, row["status"], flush=True)
            continue
        warmup, steps = (100, 100) if args.mode == "formal" else (args.warmup, args.steps)
        command = [sys.executable, "-m", "scripts.bench_kda_mha", "--arch", arch, "--backend", backend,
                   "--length", str(length), "--batch", str(batch), "--ffn", str(ffn), "--out", str(out),
                   "--warmup", str(warmup), "--steps", str(steps), "--seed", str(args.seed), *OPTIONS[option]]
        if mode.startswith("gate"):
            command += ["--numerics"]
            if args.mode == "gates":
                command += ["--numerics-length", str(length)]
        if mode == "gate-doc":
            command += ["--documents"]
        if mode == "profile":
            command += ["--profile"]
        if mode == "loader":
            command += ["--dataset", str(args.dataset), "--tokenizer", str(args.tokenizer)]
        with out.with_suffix(".log").open("x", encoding="utf-8") as log:
            log.write(json.dumps(command) + "\n")
            log.flush()
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False, env=env)
        row = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {
            "status": "error", "error": f"process exit {result.returncode}",
            "arguments": dict(arch=arch, backend=backend, length=length, batch=batch, ffn=ffn)}
        row.update(mode=mode, repeat=repeat, option=option)
        if mode == "gate":
            numerical_gates[diagnostic_key] = row.get("numerics", {}).get("accepted", False)
        out.write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(out.stem, row["status"], row.get("wall_tokens_s", row.get("error", "")), flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
