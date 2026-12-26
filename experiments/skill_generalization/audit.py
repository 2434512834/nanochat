"""Recompute every count from independent saved rollouts. No model import needed."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

RUNS = {
    "cfirst": 12,
    "explore": 16,
    "blind": 36,
    "indiv": 23,
    "joint1": 1,
    "paired": 6,
    "cmd4": 9,
    "permute": 9,
    "phrase": 6,
}


def read(f):
    with f.open(encoding="utf8") as h:
        for line in h:
            yield json.loads(line)


def check(p):
    m = json.loads((p / "metrics.json").read_text(encoding="utf8"))
    assert (
        m["data_sha256"] == hashlib.sha256((p / "data.jsonl").read_bytes()).hexdigest()
    )
    assert m["delta"] > 0 and 0 < m["rows_seen"] <= m["train"]
    # Exploratory runs sample with replacement. Never count undrawn rows as seen.
    if m["rows_seen"] != m["train"]:
        print("INCOMPLETE EXPOSURE", p, m["rows_seen"], m["train"])
        if p.parent.name != "cfirst":
            raise RuntimeError("Incomplete training exposure outside initial screen")
    labels = {}
    lookup = {}
    for row in read(p / "data.jsonl"):
        key = (row["group"], row["prompt"])
        assert key not in labels
        labels[key] = row["answer"]
        if key[0] == "train":
            lookup[key[1]] = len(lookup) // 384 + 1
    assert len(lookup) == m["train"]
    assert all(q not in lookup for g, q in labels if g not in ("train", "examples"))
    scores = defaultdict(lambda: [0, 0])
    examples = []
    outcomes = defaultdict(list)
    by_task = defaultdict(lambda: [0, 0])
    for r in read(p / "predictions.jsonl"):
        g = r["group"]
        assert labels.pop((g, r["prompt"])) == r["answer"]
        exact = r["prediction"] == r["answer"] and r["stopped"] is True
        assert r["exact"] is exact
        scores[g][0] += exact
        scores[g][1] += 1
        if g == "train" and m["train"] == 8832:
            t = lookup[r["prompt"]]
            by_task[t][0] += exact
            by_task[t][1] += 1
        if g == "examples":
            examples.append(r)
        if g.startswith(("normal-", "rewrite-", "long-", "beyond-", "unseen-")):
            outcomes[g].append(exact)
    assert all(g == "train" for g, _ in labels)
    assert dict(scores) == m["scores"]
    for split in ("normal", "rewrite", "long", "beyond", "unseen"):
        if split + "-copy" in outcomes:
            together = zip(
                *(
                    outcomes[split + "-" + k]
                    for k in ("copy", "reverse", "first", "last")
                ),
                strict=True,
            )
            m["scores"][split + "-all"] = [
                sum(all(row) for row in together),
                len(outcomes[split + "-copy"]),
            ]
    if by_task:
        assert len(by_task) == 23 and all(v[1] == 384 for v in by_task.values())
        m["scores"].update({f"{k:02}-train": v for k, v in by_task.items()})
    m["examples"] = examples
    m["model_sha256"] = hashlib.sha256((p / "model.pt").read_bytes()).hexdigest()
    return {k: v for k, v in m.items() if k not in ("chars", "config")}


def summarize(root):
    metrics = {}
    for name, count in RUNS.items():
        models = sorted((root / name).glob("*/metrics.json"))
        if len(models) != count:
            raise RuntimeError((name, len(models), count))
        metrics[name] = {m.parent.name: check(m.parent) for m in models}
    (root / "overview.json").write_text(
        json.dumps(metrics, ensure_ascii=False), encoding="utf8"
    )
    print(sum(map(len, metrics.values())), "models verified")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
