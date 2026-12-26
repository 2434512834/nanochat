"""Check exact matches again from text, and preserve separately scored final numbers."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from audit import check, read


def audit(root):
    result = {}
    baseline = None
    for path in sorted(
        [*root.glob("bpe32/*/metrics.json"), *root.glob("bpeplain/*/metrics.json")]
    ):
        m = json.loads(path.read_text(encoding="utf8"))
        folder = path.parent
        counts = defaultdict(lambda: [0, 0, 0])
        raw = []
        examples = []
        for row in read(folder / "predictions.jsonl"):
            g = row["group"]
            raw.append((g, row["prompt"], row["answer"]))
            ok = row["prediction"] == row["answer"] and row["stopped"]
            assert ok == row["exact"]
            counts[g][0] += ok
            counts[g][1] += 1
            counts[g][2] += row["unseen"]
            if g == "examples":
                examples.append(row)
        if baseline is None:
            baseline = raw
        assert baseline == raw
        assert len(raw) == len(set(raw)) and counts == m["scores"]
        assert m["params"] == 9027584
        m["examples"] = examples
        m["model_sha256"] = hashlib.sha256(
            (folder / "model.pt").read_bytes()
        ).hexdigest()
        result[folder.name] = m
    assert len(result) == 12
    assert baseline == [
        (x["group"], x["prompt"], x["answer"])
        for x in read(root / "blind/end-192-s127/data.jsonl")
    ]
    sums = {}
    for folder in sorted((root / "sums").glob("*-s*")):
        m = check(folder)
        final = defaultdict(lambda: [0, 0])
        for row in read(folder / "predictions.jsonl"):
            if row["group"] == "train" and row["prompt"].startswith("列式"):
                continue
            g = row["group"]
            pred = row["prediction"].rsplit("答", 1)[-1]
            final[g][0] += row["stopped"] and pred == row["answer"].rsplit("答", 1)[-1]
            final[g][1] += 1
        sums[folder.name] = {**m, "final_only": final}
    assert len(sums) == 9
    (root / "extra.json").write_text(
        json.dumps({"bpe": result, "sums": sums}, ensure_ascii=False), encoding="utf8"
    )
    print(len(result), len(sums), "verified")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
