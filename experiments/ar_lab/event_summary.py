"""Collect matched experiments without counting reruns as additional evidence."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

STEPS = (60, 120, 240)
SEEDS = (11, 22, 33)


def index(path):
    trials = {}
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if row["mode"] != "baseline":
            raise ValueError("Expected a plain GPT run")
        key = row["seed"], row["step"]
        if key in trials:
            raise ValueError(f"Duplicate trial {key}")
        for metric in ("loss", "grad_norm", "seconds", "lm_change"):
            if not math.isfinite(row[metric]) or row[metric] <= 0:
                raise ValueError(f"Invalid {metric} for {key}")
        for split in ("test", "rewrite"):
            m = row[split]
            if m["total"] != 120 or not 0 <= m["free"] <= 120:
                raise ValueError(f"Invalid evaluation {key}")
            if (m["ranked"] != m["free"]+m["fixed"]-m["broken"]
                    or m["ranked"] != m["named_hits"]+m["null_hits"]
                    or m["repair_broken"] or m["repaired"] < m["free"]
                    or m["incomplete_unreachable"] != 40 or m["incomplete_correct"] > 80):
                raise ValueError(f"Invalid scoring counters for {key}")
        trials[key] = row
    if set(trials) != {(s,k) for s in SEEDS for k in STEPS}:
        raise ValueError("Expected three checkpoints for each of three seeds")
    return trials


def summarize(path, replay=None):
    trials = index(path)
    if replay:
        old = index(replay)
        for key, row in trials.items():
            if {k:v for k,v in row.items() if k!="seconds"} != {k:v for k,v in old[key].items() if k!="seconds"}:
                raise ValueError(f"Replay mismatch at {key}")
    result = []
    for step in STEPS:
        rows = [trials[s,step] for s in SEEDS]
        item = dict(mode="baseline", step=step)
        for field in ("loss","grad_norm","seconds","supervised","lm_change","params"):
            item[field] = mean(r[field] for r in rows)
        for split in ("test","rewrite"):
            item[split] = {k: sum(r[split][k] for r in rows) for k in rows[0][split]}
        result.append(item)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.input,args.replay),indent=2,allow_nan=False))
