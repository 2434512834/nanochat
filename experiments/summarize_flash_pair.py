"""Aggregate paired CUDA Graph runs, excluding the first half as warmup."""
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from experiments.summarize_optimization import summarize


PAIR_SEED = 42
REPLAY_COUNTS = {f"{phase}_{length}": 100 if phase == "decode" else (3 if length > 4096 else 20)
                 for phase in ("train", "prefill", "decode") for length in (512, 2048, 12288)}
REPLAY_COUNTS["gpt_forward_backward_2048"] = 5


def formal_rounds(rounds, repeats):
    if (type(rounds) is not int or rounds < 4 or rounds % 4
            or type(repeats) is not int or rounds // 2 * repeats < 100):
        raise ValueError("Need balanced paired rounds and at least 100 replays per half")


def measurements(folder):
    reference = None
    for trial in range(1, 11):
        with (folder / f"pair-{trial}.jsonl").open(encoding="utf-8") as f:
            header, *rows = map(json.loads, f)
        if (type(header["seed"]) is not int or header["seed"] != PAIR_SEED
                or header.get("measurement_mode", "formal") != "formal"):
            raise ValueError("Unexpected seed or exploratory FlashAttention protocol")
        formal_rounds(header["rounds"], min(REPLAY_COUNTS.values()))
        # kernels 0.11.7 salts its module name with Python's process-local hash(path).
        identity = (header["seed"], header["rounds"], [
            (r["selected"], r["gpu"], r["torch"], r["cuda"], r["dtype"], r["kernel_version"],
             r.get("kernel_repo"), re.sub(r"^flash_attn3_[0-9a-f]+\.", "flash_attn3.", r["kernel_module"]))
            for r in header["verification"]
        ])
        if reference is None:
            reference = identity
        if identity != reference or [r[0] for r in identity[2]] != ["fa2", "fa3"]:
            raise ValueError("Inconsistent seed, GPU or kernel verification")
        if any(r["status"] != "passed" for r in header["verification"]):
            raise ValueError("Kernel verification failed")
        seen = set()
        for row in rows:
            arm = f'{row["phase"]}_{row["length"]}'
            if arm in seen:
                raise ValueError(f"Duplicate {arm} in trial {trial}")
            seen.add(arm)
            if arm not in REPLAY_COUNTS or row["repeats"] != REPLAY_COUNTS[arm]:
                raise ValueError(f"Unexpected workload or replay count for {arm}")
            if set(row["samples_ms"]) != {"fa2", "fa3"}:
                raise ValueError(f"Missing backend timing for {arm}")
            config = {k: row.get(k) for k in ("batch", "heads", "kv_heads", "head_dim", "layers",
                                              "width", "vocab", "repeats")}
            res = {"arm": arm, "config": json.dumps(config)}
            for backend in ("fa2", "fa3"):
                samples = row["samples_ms"][backend]
                half = len(samples) // 2
                if len(samples) != header["rounds"] or any(type(value) not in (int, float)
                                                           or not math.isfinite(value) or value <= 0
                                                           for value in samples):
                    raise ValueError(f"Invalid timing samples for {arm}/{backend}")
                ms = median(samples[half:])
                tokens = row["batch"] * (1 if row["phase"] == "decode" else row["length"])
                res[backend + "_ms"] = ms
                res[backend + "_tokens_s"] = tokens * 1000 / ms
                res[backend + "_extra_bytes"] = row["peak_extra_allocated_bytes"][backend]
            res["fa3_gain_pct"] = (res["fa2_ms"] / res["fa3_ms"] - 1) * 100
            yield res
        if seen != REPLAY_COUNTS.keys():
            raise ValueError(f"Incomplete trial {trial}")


if __name__ == "__main__":
    print("workload metric mean median stdev cv")
    for stats in summarize(measurements(Path(sys.argv[1]))):
        print(*(f"{x:.8g}" if isinstance(x, float) else x for x in stats))
