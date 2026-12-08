"""Scan the official LCCC splits and publish reproducible inputs for a local run."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from data.base.dialogue_profile_reader import iter_profile_records
from data.dialogue_formats import adapt_record
from nanochat.data_quality.text_cleaning import semantic_text_key
from nanochat.fingerprints import sha256_file
from nanochat.report_artifacts import publish_new_directory


def source_paths(directory):
    return {split: directory / f"LCCC-base_{split}.json" for split in ("train", "valid", "test")}


def prompt_key(text):
    key = semantic_text_key(text.strip()).strip()
    return key.rstrip(" 。！!？?") or key


def candidates(path, counts):
    for source, fingerprint, row, error in iter_profile_records(path):
        counts["input"] += 1
        if error:
            raise ValueError(f"{source}: {error}")
        if not isinstance(row, list) or len(row) < 2 or not all(
            isinstance(text, str) and text.strip() for text in row
        ):
            counts["invalid_dialogue"] += 1
            continue
        if len(row) % 2:
            row = row[:-1]
            counts["trailing_user_removed"] += 1
        key = prompt_key(row[0])
        if not key:
            counts["empty_prompt"] += 1
            continue
        yield key, row, fingerprint, source["record"]


def offer(sample, row, seen, capacity, rng):
    if len(sample) < capacity:
        sample.append(row)
    else:
        index = rng.randrange(seen)
        if index < capacity:
            sample[index] = row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-rows", type=int, default=64_000)
    parser.add_argument("--sft-rows", type=int, default=8_000)
    parser.add_argument("--val-rows", type=int, default=1_000, help="per training stage")
    parser.add_argument("--test-rows", type=int, default=500, help="for final generation evaluation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.base_rows, args.sft_rows, args.val_rows, args.test_rows) < 1:
        parser.error("sample sizes must be positive")

    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    paths = source_paths(args.input_dir)
    digests = {split: sha256_file(path) for split, path in paths.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as workspace:
        staged = Path(workspace) / "publish"
        staged.mkdir()
        report = sample(args, paths, digests, staged)
        publish_new_directory(staged, output)
    print(json.dumps(report), flush=True)


def sample(args, paths, digests, staged):
    rng = random.Random(args.seed)
    counts = {split: Counter() for split in paths}
    samples = {name: [] for name in ("base_train", "sft_train", "base_val", "sft_val", "test")}
    reserved = set()

    with (staged / "benchmark.jsonl").open("x", encoding="utf-8") as reference:
        test_counts = counts["test"]
        for key, row, fingerprint, record in candidates(paths["test"], test_counts):
            reserved.add(key)
            test_counts["eligible"] += 1
            text = "\n\n".join(
                f"{'用户' if index % 2 == 0 else '助手'}：\n{message.strip()}"
                for index, message in enumerate(row)
            )
            reference.write(json.dumps({"id": str(test_counts["input"]), "text": text}, ensure_ascii=False) + "\n")
            offer(samples["test"], (row, key, fingerprint, record), test_counts["eligible"], args.test_rows, rng)

    test_keys = set(reserved)
    val_counts = counts["valid"]
    for key, row, fingerprint, record in candidates(paths["valid"], val_counts):
        reserved.add(key)
        if key in test_keys:
            val_counts["test_prompt_overlap"] += 1
            continue
        name = "base_val" if hashlib.sha256(key.encode()).digest()[0] < 128 else "sft_val"
        val_counts[name] += 1
        offer(samples[name], (row, key, fingerprint, record), val_counts[name], args.val_rows, rng)

    train_counts = counts["train"]
    for key, row, fingerprint, record in candidates(paths["train"], train_counts):
        if key in reserved:
            train_counts["heldout_prompt_overlap"] += 1
            continue
        name = "base_train" if hashlib.sha256(key.encode()).digest()[0] < 224 else "sft_train"
        train_counts[name] += 1
        capacity = args.base_rows if name == "base_train" else args.sft_rows
        offer(samples[name], (row, key, fingerprint, record), train_counts[name], capacity, rng)
        if train_counts["input"] % 1_000_000 == 0:
            print(f"LCCC train records scanned: {train_counts['input']:,}", flush=True)

    for name, rows in samples.items():
        if not rows:
            raise ValueError(f"LCCC sample is empty: {name}")
        split = {"train": "train", "val": "valid", "test": "test"}[name.rsplit("_", 1)[-1]]
        rng.shuffle(rows)
        with (staged / f"{name}.jsonl").open("x", encoding="utf-8") as output:
            for dialogue, key, fingerprint, record in rows:
                row = adapt_record(dialogue, "lccc")
                row["metadata"] = {
                    "source_dataset": "LCCC-base",
                    "source_revision": "sha256:" + digests[split],
                    "source_locator": f"{paths[split].name}#record={record}",
                    "parent_document_ids": [f"lccc:{fingerprint}"],
                    "source_group_id": "lccc:prompt:" + hashlib.sha256(key.encode()).hexdigest(),
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")

    for split, path in paths.items():
        if sha256_file(path) != digests[split]:
            raise ValueError(f"LCCC input changed during sampling: {path}")
    report = {
        "seed": args.seed,
        "source_sha256": digests,
        "counts": counts,
        "sample_rows": {name: len(rows) for name, rows in samples.items()},
        "output_sha256": {
            name: sha256_file(staged / name)
            for name in ["benchmark.jsonl", *(f"{split}.jsonl" for split in samples)]
        },
    }
    (staged / "sampling.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
