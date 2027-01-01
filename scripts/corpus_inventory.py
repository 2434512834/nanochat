"""Verify published categories and compare specialist prompts against all dialogue splits."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq

from data.parquet.quality import sha256_file, verify_manifest

NAMES = {"code": "代码", "math": "数学", "logic": "逻辑", "evidence": "证据问答", "science": "科学",
         "chinese": "中文语言", "transformation": "文本转换", "extraction": "信息提取", "mixed": "混合索引",
         "general": "通用", "translation": "翻译", "writing": "写作"}
PURPOSE = {"continual": "持续学习", "formal": "专项问答", "repair": "能力修复", "project": "项目修复",
           "cold": "冷启动推理", "teacher": "教师示例", "index": "索引材料"}
LANG = {"zh": "中文", "en": "英文", "mixed": "混合语种", "other": "语种待定"}


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def _dialogue_hits(job):
    path, avoid = job
    hits = 0
    with pq.ParquetFile(path) as pf:
        for batch in pf.iter_batches(columns=["turns"], use_threads=False):
            # Compare even an isolated later question, without collapsing turn boundaries.
            for turns in batch.column(0).to_pylist():
                hits += any(compact(q) in avoid for q in turns[:-1:2])
    return hits


def _specialists(root):
    folder = root / "specialists"
    meta = json.loads((folder / "manifest.json").read_bytes())
    records, inventory = {}, []
    if {p.relative_to(folder).as_posix() for p in folder.rglob("*.jsonl")} != set(meta["files"]):
        raise ValueError("unexpected specialist files")
    for relative, info in meta["files"].items():
        path = folder / relative
        if not path.resolve().is_relative_to(folder.resolve()) or sha256_file(path) != info["sha256"]:
            raise ValueError("specialist digest mismatch")
        rows = [json.loads(s) for s in path.read_bytes().splitlines()]
        if len(rows) != info["rows"]:
            raise ValueError("specialist file count mismatch")
        if relative == "catalog.jsonl":
            catalog = rows
            continue
        purpose, topic, filename = Path(relative).parts
        inventory.append((NAMES.get(topic, topic), PURPOSE[purpose], Path(filename).stem,
                          len(rows), "specialists/" + relative))
        for i, row in enumerate(rows, 1):
            records[relative, i] = row
    train, holdout = set(), set()
    for ref in catalog:
        path = f"{ref['purpose']}/{ref['topic']}/{ref['split']}.jsonl"
        if ref["file"] != path:
            raise ValueError("specialist catalog path mismatch")
        row = records.pop((path, ref["output_line"]))
        key = compact(row["text"] if ref["purpose"] == "index" else row["prompt"])
        (train if ref["split"] == "train" else holdout).add(key)
    if records or len(catalog) != meta["records"]:
        raise ValueError("specialist catalog incomplete")
    return inventory, train, holdout


def inventory(root, workers):
    root = Path(root)
    rows, train, holdout = _specialists(root)
    dialogues = root / "dialogues"
    view = dialogues / "accepted"
    manifest = json.loads((dialogues / "catalog.json").read_bytes())
    if sha256_file(view / "manifest.json") != manifest["training_manifest_sha256"]:
        raise ValueError("dialogue manifest mismatch")
    verify_manifest(view, reject_cross_split=True, require_split_identities=False)
    if set(manifest["files"]) != {p.relative_to(dialogues).as_posix() for p in dialogues.rglob("*.parquet")}:
        raise ValueError("unexpected dialogue shards")
    for relative, info in manifest["files"].items():
        if relative.startswith("quarantine/") and sha256_file(dialogues / relative) != info["sha256"]:
            raise ValueError("quarantine integrity failure")
    overlaps = {"specialists": len(train & holdout)}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for split, summary in manifest["splits"].items():
            directory = view / split
            counts = Counter()
            files = sorted(directory.glob("*/*.parquet"))
            for f in files:
                counts[f.parent.name] += pq.read_metadata(f).num_rows
            if counts != summary["accepted"]:
                raise ValueError("category count mismatch")
            for name, count in sorted(counts.items()):
                lang, form = name.split("_", 1)
                label = LANG[lang] + {"single_turn": "单轮对话", "multi_turn": "多轮对话"}[form]
                rows.append((label, "LCCC", split, count, f"dialogues/accepted/{split}/{name}/"))
            against = holdout if split == "train" else train
            overlaps[split] = sum(pool.map(_dialogue_hits, [(p, against) for p in files]))
    if any(overlaps.values()):
        raise ValueError(f"cross-source prompt overlaps: {overlaps}")
    return rows, overlaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    rows, overlaps = inventory(args.root, args.workers)
    with (args.root / "inventory.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["类别", "用途", "集合", "记录数", "相对路径"])
        writer.writerows(sorted(rows))
    print(json.dumps(dict(status="PASS", overlaps=overlaps, inventory_rows=len(rows))))
