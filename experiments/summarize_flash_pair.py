"""Aggregate paired CUDA Graph runs, excluding the first half as warmup."""
import json
from pathlib import Path
import re
from statistics import median
import sys

from experiments.summarize_optimization import summarize


def measurements(folder):
    reference = None
    for trial in range(1, 11):
        with (folder / f"pair-{trial}.jsonl").open(encoding="utf-8") as f:
            header, *rows = map(json.loads, f)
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
            config = {k: row.get(k) for k in ("batch", "heads", "kv_heads", "head_dim", "layers",
                                              "width", "vocab", "repeats")}
            res = {"arm": arm, "config": json.dumps(config)}
            for backend in ("fa2", "fa3"):
                samples = row["samples_ms"][backend]
                half = len(samples) // 2
                if len(samples) != header["rounds"] or half % 2 or half * row["repeats"] < 100:
                    raise ValueError("Need balanced paired rounds and at least 100 replays per half")
                ms = median(samples[half:])
                tokens = row["batch"] * (1 if row["phase"] == "decode" else row["length"])
                res[backend + "_ms"] = ms
                res[backend + "_tokens_s"] = tokens * 1000 / ms
                res[backend + "_extra_bytes"] = row["peak_extra_allocated_bytes"][backend]
            res["fa3_gain_pct"] = (res["fa2_ms"] / res["fa3_ms"] - 1) * 100
            yield res
        if len(seen) != 10:
            raise ValueError(f"Incomplete trial {trial}")


if __name__ == "__main__":
    print("workload metric mean median stdev cv")
    for stats in summarize(measurements(Path(sys.argv[1]))):
        print(*(f"{x:.8g}" if isinstance(x, float) else x for x in stats))
