"""Re-run both prefix orders against the same fixed, real Wikipedia subset."""

import argparse
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter

import pyarrow.parquet as pq

from data.parquet.convert_to_parquet import convert_datasets


def sample(root, work):
    source = work / "source"
    source.mkdir(parents=True)
    for split, limit in (("train", 2000), ("val", 500), ("test", 500)):
        count = 0
        with (source / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for path in sorted((root / split).glob("*.parquet")):
                with pq.ParquetFile(path) as reader:
                    for batch in reader.iter_batches(columns=["text", "source_document_id"], batch_size=256):
                        for row in batch.to_pylist()[: limit - count]:
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                            count += 1
                        if count == limit:
                            break
                if count == limit:
                    break
        if count != limit:
            raise ValueError(f"Too few Wikipedia {split} documents")
    config = {"datasets": [{"name": "wiki", "path": "source", "document_id_field": "source_document_id",
                            "split_files": {split: f"{split}.jsonl" for split in ("train", "val", "test")}}]}
    convert_datasets(config, work, work / "converted")
    return work / "converted/wiki"


def measure(source, work, baseline, current):
    results = {"lexical": [], "rare_first": []}
    for repeat in range(3):
        arms = [("lexical", baseline), ("rare_first", current)]
        if repeat % 2:
            arms.reverse()
        for label, root in arms:
            output = work / f"{label}-{repeat}"
            shutil.copytree(source, output, copy_function=os.link)
            started = perf_counter()
            subprocess.run([sys.executable, "-m", "data.cli", "near-duplicates", "--full-scan",
                            "--dataset-dir", str(output)], cwd=root,
                           env={**os.environ, "PYTHONPATH": str(root)}, check=True,
                           stdout=subprocess.DEVNULL)
            elapsed = perf_counter() - started
            report = json.loads((output / "near_duplicate_report.json").read_text())
            results[label].append({"seconds": elapsed, "rows": report["compared_documents"],
                                   "pairs": report["candidate_pairs"],
                                   "candidate_comparisons": report["candidate_comparisons"],
                                   "candidate_sha256": report["review_candidates_sha256"]})
    if len({row["candidate_sha256"] for rows in results.values() for row in rows}) != 1:
        raise ValueError("The prefix ordering changed the exact near-duplicate set")
    return {name: {"median_seconds": median(row["seconds"] for row in rows), "runs": rows}
            for name, rows in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--baseline-code", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    subset = sample(args.dataset, work)
    current = Path(__file__).resolve().parents[1]
    result = measure(subset, work, args.baseline_code.resolve(), current)
    (work / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
