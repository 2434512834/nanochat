"""Recreate actual data and verify the serialized bytes against A800 run manifests."""

import csv
import hashlib
import json
from pathlib import Path

from modules import TITLES, cases


def encoded(rows):
    return "".join(
        json.dumps({"group": g, "prompt": q, "answer": a}, ensure_ascii=False) + "\n"
        for g, examples in rows.items()
        for q, a in examples
    ).encode()


def check_hash(rows, expected):
    if hashlib.sha256(encoded(rows)).hexdigest() != expected["data_sha256"]:
        raise ValueError("Data generator differs from the training artifact")


def joint_rows(sets):
    out = {"train": []}
    for t, d in enumerate(sets, 1):
        out["train"].extend(d["train"])
        out.update({f"{t:02}-{g}": v for g, v in d.items() if g != "train"})
    return out


def result(group, prefix, key):
    vals = [
        r["scores"][key] for name, r in group.items() if name.startswith(prefix + "-s")
    ]
    assert len(vals) == 3
    return sum(k for k, n in vals), sum(n for k, n in vals)


def pct(count):
    return f"{100 * count[0] / count[1]:.1f}"


def export(root):
    metrics = json.loads((root / "evidence/overview.json").read_text(encoding="utf8"))
    data = root / "datasets"
    data.mkdir(exist_ok=True)
    sets = [
        [cases(t, 384, 1, varied) for t in range(1, 24)] for varied in (False, True)
    ]
    for flag, arm in enumerate(["base", "varied"]):
        for key, m in metrics["paired"].items():
            if key.startswith(arm + "-"):
                check_hash(joint_rows(sets[flag]), m)
    col = [
        "编号",
        "代表任务",
        "单项训练",
        "单项新内容",
        "单项改写",
        "联合基础训练",
        "基础新内容",
        "基础改写",
        "联合多样训练",
        "多样新内容",
        "多样改写",
        "改写变化pp",
    ]
    lines = []
    with (root / "modules.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(col)
        for t, title in enumerate(TITLES, 1):
            name = f"{t:02}"
            folder = data / name
            folder.mkdir(exist_ok=True)
            solo = cases(t)
            one = metrics["indiv"][name]
            check_hash(solo, one)
            for k, v in sets[1][t - 1].items():
                (folder / (k + ".jsonl")).write_bytes(encoded({k: v}))
            (folder / "train_base.jsonl").write_bytes(
                encoded({"train": sets[0][t - 1]["train"]})
            )
            (folder / "solo_test.jsonl").write_bytes(
                encoded({k: v for k, v in solo.items() if k not in ("train", "dev")})
            )
            keys = ["train", "same", "rewrite"]
            individual = [pct(one["scores"][k]) for k in keys]
            both = [
                pct(result(metrics["paired"], arm, f"{name}-{k}"))
                for arm in ("base", "varied")
                for k in keys
            ]
            diff = (
                result(metrics["paired"], "varied", f"{name}-rewrite")[0]
                - result(metrics["paired"], "base", f"{name}-rewrite")[0]
            )
            row = [name, title] + individual + both + [f"{100 * diff / 384:+.1f}"]
            writer.writerow(row)
            lines.append(row)
    with (root / "per_seed.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "experiment",
                "run",
                "group",
                "exact",
                "count",
                "percent",
                "unique_rows_seen",
                "steps",
                "seed",
            ]
        )
        for exp, runs in metrics.items():
            for name, m in runs.items():
                for g, v in m["scores"].items():
                    writer.writerow(
                        [
                            exp,
                            name,
                            g,
                            *v,
                            pct(v),
                            m["rows_seen"],
                            m["steps"],
                            m["seed"],
                        ]
                    )
    with (root / "averages.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "experiment",
                "arm",
                "group",
                "exact",
                "count",
                "percent",
                "seed73",
                "seed127",
                "seed211",
            ]
        )
        for exp in ("blind", "paired", "cmd4", "permute", "phrase"):
            group = metrics[exp]
            for arm in sorted({k.rsplit("-s", 1)[0] for k in group}):
                for key in group[arm + "-s73"]["scores"]:
                    v = result(group, arm, key)
                    each = [
                        pct(group[f"{arm}-s{s}"]["scores"][key]) for s in (73, 127, 211)
                    ]
                    writer.writerow([exp, arm, key, *v, pct(v), *each])
    print("All 23 individual and 6 joint dataset digests match.")
    print(" ".join(r[0] for r in lines if all(float(x) >= 90 for x in r[8:11])))
    return [col, *lines]


if __name__ == "__main__":
    import sys

    export(Path(sys.argv[1]))
