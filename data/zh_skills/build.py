"""Build a compact, split-isolated Chinese curriculum and scoring sets."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from . import (
    contrast,
    dialogue,
    edits,
    exact,
    formats,
    heldout,
    language,
    practical,
    precision_data,
    reason,
    writing,
)
from .core import CATALOG, SPLITS, Deck, digest, dump, key, label, scene


def rows():
    for s in range(12):
        d = Deck(s)
        a, _, _, _, site, item, *_ = p = scene(s)
        precision_data.render(d, s, label(s), a, site, item)
        contrast.generate(d, s, label(s), p)
        for mod in (edits, dialogue, formats, practical, reason, writing):
            mod.generate(d, p)
        if s % 2 == 0:
            language.generate(d, s // 2)
            writing.originals(d, s // 2)
        yield from d.rows
    for s, items in [(8, heldout.VALIDATION), (10, heldout.TEST)]:
        d = Deck(s)
        d.group = d.split + "-independent"
        heldout.add(d, items)
        if s == 10:
            heldout.transfer(d)
        yield from d.rows


def public(r):
    return {
        "task_id": r["task_id"],
        "messages": r["context"] + [{"role": "user", "content": r["input"]}],
    }


def messages(r):
    return {
        "messages": public(r)["messages"]
        + [{"role": "assistant", "content": r["expected_output"]}]
    }


def check(data):
    seen, counts, groups, inputs = {}, {}, {}, {}
    raw_texts = {}
    for r in data:
        split = r["split"]
        assert groups.setdefault(r["group_id"], split) == split
        mid = r["module"]
        for i in r["skills"]:
            counts.setdefault((mid, i), Counter())[split] += 1
        for m in public(r)["messages"]:
            if m["role"] == "user":
                k = key(m["content"])
                if inputs.setdefault(k, split) != split:
                    raise ValueError(("leak", split, m["content"][:110]))
        uid = r["task_id"]
        if uid in seen:
            raise ValueError(("duplicate", seen[uid]["module"], mid, r["input"][:130]))
        seen[uid] = r
        if r["plan"]:
            ops, raw = exact.parse(r["input"])
            assert ops == r["plan"], r
            assert raw_texts.setdefault(key(raw), split) == split
            assert exact.answer(r["input"]) == r["expected_output"], r
    return counts


PHASES = [
    [1, 2, 3, 4, 9, 10, 11, 12, 16, 17, 22],
    [5, 6, 7, 8, 13, 14, 21],
    [15, 18, 19, 20, 23],
]


def compact(train):
    """Dedupe intent surfaces, retain at least two scenes for other targets."""
    sigs = set()
    for r in train:
        if r["plan"]:
            inst = r["input"].partition(exact.MARK)[0]
            k = (inst, r["case"])
        else:
            if r["group_id"] not in (
                "scene-00",
                "scene-01",
                "scene-02",
                "scene-03",
                "scene-04",
                "scene-06",
            ):
                continue
            if r["module"] in ("D05", "D09", "D12", "D14", "D15", "D08"):
                yield r
                continue
            k = (
                r["module"],
                tuple(r["skills"]),
                r["group_id"] if r["group_id"] in ("scene-00", "scene-01") else 2,
            )
        if k not in sigs:
            yield r
            sigs.add(k)


def write_rows(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        for row in data:
            f.write(dump(row) + "\n")


def build(out):
    import csv

    import pyarrow as pa
    import pyarrow.parquet as pq

    data = list(rows())
    counts = check(data)
    assert sum(len(x["skills"]) for x in CATALOG.values()) == len(counts)
    assert all(len(c) == 3 for c in counts.values())
    out.mkdir(parents=True, exist_ok=False)
    stats = {}
    for split in SPLITS:
        sub = [r for r in data if r["split"] == split]
        write_rows(out / "router" / (split + ".jsonl"), (r for r in sub if r["plan"]))
        random.Random(1103).shuffle(sub)
        stats[split] = {
            "total": len(sub),
            "exact": sum(r["validator"] == "exact" for r in sub),
            "executable": sum(bool(r["plan"]) for r in sub),
            "modules": Counter(r["module"] for r in sub),
        }
        write_rows(out / "tasks" / (split + ".jsonl"), sub)
        if split != "train":
            write_rows(out / "prompts" / (split + ".jsonl"), map(public, sub))
            write_rows(out / "router_prompts" / (split + ".jsonl"),
                       (public(r) for r in sub if r["plan"]))
        write_rows(out / "sft" / (split + ".jsonl"), map(messages, sub))
        for num in CATALOG:
            mid = f"D{int(num):02d}"
            write_rows(
                out / "by_module" / mid / (split + ".jsonl"),
                (r for r in sub if r["module"] == mid),
            )
        path = (
            out
            / "parquet"
            / ("val" if split == "validation" else split)
            / "part-00000.parquet"
        )
        path.parent.mkdir(parents=True, exist_ok=False)
        table = pa.table(
            {
                "turns": [[m["content"] for m in messages(r)["messages"]] for r in sub],
                "sample_id": [r["task_id"] for r in sub],
            }
        )
        pq.write_table(table, path, compression="zstd", row_group_size=256)
        if split == "test":
            continue
        plan_rows = {}
        for r in sub:
            if r["plan"]:
                inst = r["input"].split(exact.MARK)[0]
                plan_rows[inst] = {
                    "messages": [
                        {
                            "role": "user",
                            "content": "只输出操作名组成的紧凑JSON数组，按执行顺序排列。\n"
                            + inst,
                        },
                        {"role": "assistant", "content": dump(r["plan"])},
                    ]
                }
        write_rows(out / "plans" / (split + ".jsonl"), plan_rows.values())
        mini = list(compact(sub)) if split == "train" else sub
        if split == "train":
            covered = {(r["module"], i) for r in mini for i in r["skills"]}
            assert covered == set(counts), set(counts) - covered
            stats[split]["compact"] = len(mini)
            stats[split]["unique_plan_prompts"] = len(plan_rows)
            write_rows(out / "compact" / "train.jsonl", map(messages, mini))
            write_rows(
                out / "compact" / "ids.jsonl", ({"task_id": r["task_id"]} for r in mini)
            )
        for i, phase in enumerate(PHASES):
            phase_rows = [r for r in mini if int(r["module"][1:]) in phase]
            write_rows(
                out / "compact" / f"P{i}" / (split + ".jsonl"),
                map(messages, phase_rows),
            )
            stats[split][f"P{i}"] = len(phase_rows)
    train_forms = {
        key(r["input"].split(exact.MARK)[0])
        for r in data
        if r["plan"] and r["split"] == "train"
    }
    for r in data:
        if r["split"] != "train" and r["plan"]:
            assert key(r["input"].split(exact.MARK)[0]) not in train_forms, r
    with (out / "coverage.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["模块", "名称", "编号", "子能力", "训练", "验证", "测试"])
        for k, g in CATALOG.items():
            mid = f"D{int(k):02d}"
            for i, sk in enumerate(g["skills"], 1):
                w.writerow(
                    [mid, g["name"], i, sk, *[counts[(mid, i)][s] for s in SPLITS]]
                )
    files = {
        path.relative_to(out).as_posix(): digest(path.read_bytes())
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "version": "zh23-1",
        "stats": stats,
        "skills": len(counts),
        "files": files,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(dump(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
