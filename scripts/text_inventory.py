"""Build an isolated, content-addressed Parquet view for the single-card launchers."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from eval.fixed_scoring import sha256_file
from nanochat.dataset import DATASET_SPLITS, get_parquet_paths
from nanochat.training_routes.admission import prompt_key, questions
from tasks.lccc import classify_lccc_turns

COLUMNS = {"base": "text", "dialogue": "turns"}


def files(root, *, base_only=False):
    return [(name, split, Path(file)) for name in (("base",) if base_only else COLUMNS) for split in DATASET_SPLITS
            if split != "test" or (root / name / split).is_dir()
            for file in get_parquet_paths(split, root / name)]


def fingerprints(root, *, base_only=False):
    return {p.relative_to(root).as_posix(): sha256_file(p) for _, _, p in files(root, base_only=base_only)}


def identities(path, name, stats):
    with pq.ParquetFile(path) as shard:
        for batch in shard.iter_batches(columns=[COLUMNS[name]], batch_size=2048):
            for value in batch.column(0).to_pylist():
                stats["rows"] += 1
                if name == "base":
                    yield (prompt_key(value),)
                else:
                    decision = classify_lccc_turns(value)
                    if decision["status"] != "accepted":
                        raise ValueError(f"Unusable dialogue in {path}: {decision['reason_code']}")
                    stats["odd_tail_removed"] += len(value) % 2
                    yield tuple(questions(decision["messages"]))


def stage_inputs(source, dest, excluded, *, base_only=False):
    """Keep validation keys only in RAM. Stream training keys to the exclusion inventory."""
    shards = files(source, base_only=base_only)
    stats = {f"{name}/{split}": Counter() for name, split, _ in shards}
    validation, held = {}, set()
    test_keys = set()
    for name, split, path in shards:
        if split == "test":
            target = dest / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            counter = stats[f"{name}/test"]
            test_keys.update(key for keys in identities(target, name, counter) for key in keys)
            if not counter["rows"]:
                raise ValueError(f"Empty Test shard: {path}")
            counter["kept"] = counter["rows"]
    if test_keys & excluded:
        raise ValueError("Test overlaps model-selection development data")
    for name, split, path in shards:
        if split == "val":
            rows = list(identities(path, name, stats[f"{name}/val"]))
            if any(not test_keys.isdisjoint(keys) for keys in rows):
                raise ValueError(f"Test overlaps validation data: {path}")
            held.update(k for row in rows for k in row)
            validation[path] = rows
    hits = set(excluded)
    with (dest / "training.sha256").open("wb") as out:
        for name, split, path in shards:
            if split != "train":
                continue
            target = dest / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            for keys in identities(target, name, stats[f"{name}/train"]):
                if not test_keys.isdisjoint(keys):
                    raise ValueError(f"Test overlaps training data: {path}")
                for key in keys:
                    if key in excluded:
                        raise ValueError(f"Development prompt in training data: {path}")
                    if key in held:
                        hits.add(key)
                    out.write(key.hex().encode("ascii") + b"\n")
        for path, rows in validation.items():
            rel = path.relative_to(source)
            counter = stats[f"{rel.parts[0]}/val"]
            keep = []
            for keys in rows:
                accept = hits.isdisjoint(keys)
                keep.append(accept)
                if accept:
                    hits.update(keys)
                    counter["kept"] += 1
                    for key in keys:
                        out.write(key.hex().encode("ascii") + b"\n")
            if any(keep):
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with pq.ParquetFile(path) as shard:
                    pq.write_table(shard.read().filter(pa.array(keep)), target)
    for name in (("base",) if base_only else COLUMNS):
        if not stats[f"{name}/val"]["kept"] or not stats[f"{name}/train"]["rows"]:
            raise ValueError(f"No independent training/validation rows remain for {name}")
    return stats


def verify_view(root, manifest):
    base_only = manifest.get("identity", {}).get("base_only", False)
    if (fingerprints(root, base_only=base_only) != manifest["shards"] or
            sha256_file(root / "training.sha256") != manifest["inventory_digest"]):
        raise ValueError("Staged Parquet data or exclusion inventory changed")


def prepare_view(source, cache, cases, *, base_only=False):
    source = source.resolve()
    cache = cache.resolve()
    if any(cache.is_relative_to(source / name) for name in COLUMNS):
        raise ValueError("Do not stage into an input directory")
    excluded = {k for case in cases for k in questions(case["messages"])}
    identity = dict(version=2, raw=fingerprints(source, base_only=base_only), dev=sorted(k.hex() for k in excluded))
    if base_only:
        identity["base_only"] = True
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / key
    with FileLock(str(root) + ".lock"):
        if root.exists():
            manifest = json.loads((root / "manifest.json").read_bytes())
            if manifest["identity"] != identity:
                raise ValueError("Parquet source identity changed")
            verify_view(root, manifest)
        else:
            with TemporaryDirectory(dir=cache) as temp:
                stage = Path(temp) / "view"
                stage.mkdir()
                stats = stage_inputs(source, stage, excluded, base_only=base_only)
                manifest = dict(identity=identity, stats=stats, shards=fingerprints(stage, base_only=base_only),
                                inventory_digest=sha256_file(stage / "training.sha256"))
                if fingerprints(source, base_only=base_only) != identity["raw"]:
                    raise ValueError("Parquet sources changed during staging")
                (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
                stage.rename(root)
    return root, manifest


def bind_view(spec, root, manifest):
    from scripts.sft_cycle import check_inputs, replace_input, validate
    replacements = []
    for stage in spec["stages"]:
        if stage["mode"] == "sft":
            check_inputs(stage["args"])
            if "local_recipe" in stage:
                validate(stage)
                if manifest.get("identity", {}).get("base_only"):
                    from scripts.sft_cycle import audit_rows
                    train, _ = audit_rows(stage)
                    prompts = {key for row in train for key in questions(row["messages"])}
                    for name, split, path in files(root, base_only=True):
                        if split in ("val", "test") and any(not prompts.isdisjoint(keys)
                                                  for keys in identities(path, name, Counter())):
                            label = "validation" if split == "val" else "Test"
                            raise ValueError(f"SFT train prompt in BASE {label}: {path}")
                continue
        if stage["mode"] in ("tokenizer", "base", "sft"):
            name, option = ("dialogue", "--sft-dataset-path") if stage["mode"] == "sft" else ("base", "--dataset-path")
            args = replace_input(stage["args"], option, f"data/{name}", [f"{option}={root / name}"])
            replacements.append((stage, args))
    for stage, args in replacements:
        stage["args"] = args
    spec["parquet_view"] = dict(directory=str(root), **manifest)
