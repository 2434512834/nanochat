"""Independently check the accepted dialogue partitions without reading quarantine.

Run with python -m scripts.check_clean_dialogues ROOT --workers 6.
Counts are per offending row and criterion. They can overlap. Only held-out
identities and one Arrow batch per worker are kept in memory.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq

from data.parquet.quality import normalized_hash


_COLUMNS = ("text", "turns", "normalized_sha256", "pairs", "form", "category", "sample_id")
_SPLITS = ("test", "val", "train")


def _compact(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def _scan(path, held, save=None):
    """Compare against previous splits only. Preserve role boundaries in SFT keys."""
    rows, errors = 0, Counter()
    with pq.ParquetFile(path) as reader:
        if not set(_COLUMNS).issubset(reader.schema_arrow.names):
            return 0, Counter(missing_columns=1)
        for batch in reader.iter_batches(batch_size=4096, columns=list(_COLUMNS), use_threads=False):
            for text, turns, digest, pairs, form, category, sample in zip(
                *(batch.column(k).to_pylist() for k in _COLUMNS), strict=True
            ):
                rows += 1
                if not isinstance(sample, str) or not sample.strip():
                    errors["sample_id"] += 1
                if category != path.parent.name:
                    errors["category"] += 1
                if (not isinstance(turns, list) or len(turns) < 2
                        or any(not isinstance(s, str) or not s.strip() for s in turns)):
                    errors["turns"] += 1
                    continue
                count = len(turns) // 2
                if type(pairs) is not int or pairs != count:
                    errors["pairs"] += 1
                if form != ("multi_turn" if count > 1 else "single_turn"):
                    errors["form"] += 1
                if text != "\n".join(turns):
                    errors["text"] += 1
                if not isinstance(text, str) or digest != normalized_hash(text):
                    errors["normalized_sha256"] += 1
                if not isinstance(text, str):
                    continue
                flat = _compact(text)
                # An odd final user utterance is part of BASE text but receives no SFT reply.
                complete = tuple(_compact(s) for s in turns[:2 * count])
                prompts = [complete[:i] for i in range(1, len(complete), 2)]
                for name, (texts, conversations, contexts) in held.items():
                    if flat in texts:
                        errors[f"flat_vs_{name}"] += 1
                    if complete in conversations:
                        errors[f"sft_vs_{name}"] += 1
                    if any(p in contexts for p in prompts):
                        errors[f"prompt_vs_{name}"] += 1
                if save is not None:
                    save[0].add(flat)
                    save[1].add(complete)
                    save[2].update(prompts)
    if not rows:
        errors["empty_shard"] += 1
    return rows, errors


def _init_worker(held):
    global _worker_held
    _worker_held = held


def _train_shard(path):
    return _scan(path, _worker_held)


def check(root, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    accepted = Path(root) / "accepted"
    paths = {split: [] for split in _SPLITS}
    errors, totals, held = Counter(), {}, {}
    for path in sorted(accepted.rglob("*.parquet")):
        parts = path.relative_to(accepted).parts
        if len(parts) != 3 or parts[0] not in paths or not path.resolve().is_relative_to(accepted.resolve()):
            errors["unexpected_path"] += 1
            continue
        paths[parts[0]].append(path)

    def tally(split, results):
        total = 0
        for rows, issues in results:
            total += rows
            errors.update({f"{split}/{key}": count for key, count in issues.items()})
        totals[split] = {"rows": total, "shards": len(paths[split])}
        if not total:
            errors[f"{split}/empty_split"] += 1

    for split in ("test", "val"):
        index = (set(), set(), set())
        tally(split, (_scan(path, held, index) for path in paths[split]))
        held[split] = index
    if workers == 1 or not paths["train"]:
        tally("train", (_scan(path, held) for path in paths["train"]))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(paths["train"])),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(held,)) as pool:
            tally("train", pool.map(_train_shard, paths["train"]))
    return {"status": "FAIL" if errors else "PASS", "splits": totals, "errors": dict(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        report = check(args.root, args.workers)
    except (ValueError, OSError, RuntimeError) as exc:
        # An Arrow exception may include offending data. Never emit it as a sample.
        report = {"status": "BLOCKED", "error_type": type(exc).__name__}
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
