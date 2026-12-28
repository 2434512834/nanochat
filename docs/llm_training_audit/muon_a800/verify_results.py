"""Replay consistency checks on the archived A800 measurements, without CUDA."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.muon_report import compare, samples, summary


def read_jsonl(path):
    # These logs also contain training progress messages.
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, check_source=False):
    if check_source:
        for line in (root / "code.sha256").read_text().splitlines():
            expected, name = line.split()
            path = Path(name).resolve()
            require(path.is_relative_to(Path.cwd()), "Invalid source path")
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)

    rows = []
    folders = [root / "full/0-c0-full", *sorted((root / "post").glob("*-full"))]
    gpu = samples(root / "post_device.csv")
    for folder in folders:
        flags = json.loads((folder / "flags.json").read_bytes())
        common = [f for f in flags if not f.startswith("--muon-update-chunk=")]
        updates = json.loads((folder / "updates.json").read_bytes())
        budget = [(u["nominal_tokens"], u["valid_targets"]) for u in updates]
        if not rows:
            baseline, batches = common, budget
        require(common == baseline and budget == batches, f"Changed inputs in {folder}")
        events = read_jsonl(folder / "phases.jsonl")
        micros = [e["micros"] for e in events if e["phase"] == "cuda_ms"]
        require(micros == [128, 128], f"Incomplete accumulation in {folder}")
        row = summary(folder, gpu if rows else samples(root / "device.csv"))
        require(row["status"] == "OK" and row["gpu_samples"] > 0, str(folder))
        require(
            f"--muon-update-chunk={row['chunk']}" in flags, "Chunk metadata mismatch"
        )
        rows.append(row)
    chunks = [0, 2, 4, 8, 16, 32, 64]
    rows.sort(key=lambda r: r["chunk"])
    require([r["chunk"] for r in rows] == chunks, "Missing or duplicate trials")
    compare(rows)
    require(
        rows == json.loads((root / "report/summary.json").read_bytes()),
        "Report mismatch",
    )

    dims = read_jsonl(root / "dims_fixed.log")
    keys = {
        (tuple(r["shape"]), r["scale"], r["bf16"], r["steps"], r["chunk"]) for r in dims
    }
    require(len(keys) == len(dims) == 420, "Incomplete matrix coverage")
    require(all(r["equal"] == [True] * 3 for r in dims), "Matrix or state mismatch")
    atomic = read_jsonl(root / "atomic.jsonl")
    require(
        {(r["chunk"], r["bad"]) for r in atomic if r["atomic"]}
        == {(c, bad) for c in chunks for bad in ("nan", "inf", "-inf")},
        "Atomicity check",
    )
    for n in (4, 12):
        trial = read_jsonl(root / f"retry{n}.log")
        require(
            [r["step"] for r in trial] == list(range(1, n + 1)), "Incomplete trajectory"
        )
        require(
            all(r["restored"] == (r["step"] > n // 2) for r in trial), "Restore point"
        )
        for key in ("weights_sha256", "optimizer_sha256"):
            require(len(bytes.fromhex(trial[-1][key])) == 32, f"Missing {key}")
    hashes = read_jsonl(root / "hashes.jsonl")
    require(sorted(r["chunk"] for r in hashes) == chunks[1:], "Missing checkpoints")
    return {
        "verified_trials": len(rows),
        "verified_matrix_rows": len(keys),
        "checkpoint_distinct": {
            key: len({r[key] for r in hashes})
            for key in ("rng", "loader", "model", "optim")
        },
        "aa_gradient_mismatches": read_jsonl(root / "aa3.log")[-1]["grad_mismatches"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-source", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.check_source), indent=2))
