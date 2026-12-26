"""Recheck the archived WSL and A800 acceptance evidence, without a CUDA runtime."""

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def records(path, key):
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("{"):
            obj = json.loads(line)
            if key in obj:
                rows.append(obj)
    return rows


def main(root):
    cloud, local = root / "cloud", root / "wsl"
    manifest = (root / "rc2.sha256").read_bytes()
    assert (cloud / "source.sha256").read_bytes() == manifest
    names = [line.split("  ", 1)[1] for line in manifest.decode().splitlines()]
    assert len(names) == len(set(names)) == 869
    for path in [
        local / "before.sha",
        local / "after.sha",
        cloud / "published.sha",
        cloud / "before-reverse.sha",
        cloud / "after-reverse.sha",
    ]:
        assert path.read_text().splitlines() == [f"{name}: OK" for name in names]
    plan = (cloud / "final-plan.json").read_bytes()
    for folder in ("d32", "reverse"):
        assert (cloud / folder / "plan.log").read_bytes() == plan
    assert (cloud / "rc2auto.status").read_text().strip() == "0"
    assert "resume=0" in (cloud / "rc2.status").read_text()
    assert (local / "final.status").read_text().strip() == "0"
    suite = json.loads((local / "suite.json").read_text())
    assert suite["historical_rerun"] == {"passed": 547}
    assert suite["new"] == {"passed": 42}
    assert not {"failure", "error"} & suite["with_optins"].keys()
    result = {
        "source_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "plan_sha256": hashlib.sha256(plan).hexdigest(),
        "wsl": suite,
    }
    steps = records(cloud / "resume100.log", "step")
    assert [r["step"] for r in steps] == list(range(1, 101))
    assert all(
        r["chunk"] == 4
        and r["restored"] == (r["step"] > 50)
        and r["valid"] > 0
        and math.isfinite(r["loss"])
        and math.isfinite(r["stats"]["global_grad_norm"])
        for r in steps
    )
    result["pair"] = {
        "updates": len(steps),
        "restored": sum(r["restored"] for r in steps),
        "valid": sum(r["valid"] for r in steps),
        "first": steps[0],
        "last": steps[-1],
    }
    runs = []
    comparisons = []
    for folder, trial in (("report", "d32"), ("report-telemetry", "reverse")):
        a, b = json.loads((cloud / folder / "summary.json").read_text())
        assert (a["chunk"], b["chunk"]) == (0, 4)
        for row in (a, b):
            assert row["status"] == "OK" and row["steps"] == 2
            assert row["tokens"] == 524288 and row["valid"] == 508972
            assert math.isfinite(row["bpb"])
        for key in ("loss", "grad_norm"):
            assert a[key] == b[key]
        # Preserve negative results as well as positive ones in the report.
        arms = {}
        for path in (cloud / trial / "capacity").glob("*-full"):
            meta = json.loads((path / "result.json").read_text())
            chunk = meta["chunk"]
            assert meta["bpb"] == {0: a, 4: b}[chunk]["bpb"]
            rows = json.loads((path / "updates.json").read_text())
            assert len(rows) == 2
            arms[chunk] = [
                {k: r[k] for k in ("valid_targets", "loss_nats_sum", "optimizer_stats",
                                    "lr_multiplier", "learning_rates", "fp16_overflows")}
                for r in rows
            ]
        assert arms[0] == arms[4]
        comparisons.append({
            "trial": trial,
            "training_metrics_exact": True,
            "bpb_exact": a["bpb"] == b["bpb"],
            "bpb_delta": b["bpb"] - a["bpb"],
        })
        runs.append([a, b])
    result["full_batch_checks"] = comparisons
    result["full_batch"] = runs
    rates = [
        sum(r["valid"] for r in pair)
        / sum(r["steps"] * r["step_ms"] / 1000 for r in pair)
        for pair in zip(*runs, strict=True)
    ]
    result["combined"] = {
        "effective_tps": rates,
        "change_pct": 100 * (rates[1] / rates[0] - 1),
    }
    with (cloud / "ce100/metrics.csv").open() as f:
        ce = list(csv.DictReader(f))
    assert [r["case"] for r in ce] == ["baseline", "ce"]
    assert all(r["status"] == "OK" and int(r["steps"]) == 105 for r in ce)
    result["cross_entropy"] = ce
    reader = {}
    for device in ("cpu", "cuda"):
        for r in records(local / (device + "_final.jsonl"), "work"):
            train = "seconds" in r
            data = r["seconds" if train else "records_per_second"]
            old, new = data["old"], data["cached"]
            assert len(old) == len(new) == (10 if train else 20)
            speed = statistics.median(
                a / b if train else b / a for a, b in zip(old, new, strict=True)
            )
            reader[device + "-" + r["work"]] = {
                "median": [statistics.median(x) for x in (old, new)],
                "paired_speed_pct": (speed - 1) * 100,
            }
    result["reader"] = reader
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if "--require-identical-bpb" in sys.argv:
        for item in comparisons:
            assert item["bpb_exact"], comparisons


if __name__ == "__main__":
    main(Path(sys.argv[1]))
