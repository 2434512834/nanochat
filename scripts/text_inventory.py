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
from nanochat.dataset import get_parquet_paths
from nanochat.training_routes.admission import prompt_key, questions
from tasks.lccc import classify_lccc_turns

COLUMNS = {"base": "text", "dialogue": "turns"}


def files(root):
    return [(name, split, Path(file)) for name in COLUMNS for split in ("train", "val")
            for file in get_parquet_paths(split, root / name)]


def fingerprints(root):
    return {p.relative_to(root).as_posix(): sha256_file(p) for _, _, p in files(root)}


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


def stage_inputs(source, dest, excluded):
    """Keep validation keys only in RAM. Stream training keys to the exclusion inventory."""
    shards = files(source)
    stats = {f"{name}/{split}": Counter() for name, split, _ in shards}
    validation, held = {}, set()
    for name, split, path in shards:
        if split == "val":
            rows = list(identities(path, name, stats[f"{name}/val"]))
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
    for name in COLUMNS:
        if not stats[f"{name}/val"]["kept"] or not stats[f"{name}/train"]["rows"]:
            raise ValueError(f"No independent training/validation rows remain for {name}")
    return stats


def verify_view(root, manifest):
    if (fingerprints(root) != manifest["shards"] or
            sha256_file(root / "training.sha256") != manifest["inventory_digest"]):
        raise ValueError("Staged Parquet data or exclusion inventory changed")


def prepare_view(source, cache, cases):
    source = source.resolve()
    cache = cache.resolve()
    if any(cache.is_relative_to(source / name) for name in COLUMNS):
        raise ValueError("Do not stage into an input directory")
    excluded = {k for case in cases for k in questions(case["messages"])}
    identity = dict(version=1, raw=fingerprints(source), dev=sorted(k.hex() for k in excluded))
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
                stats = stage_inputs(source, stage, excluded)
                manifest = dict(identity=identity, stats=stats, shards=fingerprints(stage),
                                inventory_digest=sha256_file(stage / "training.sha256"))
                if fingerprints(source) != identity["raw"]:
                    raise ValueError("Parquet sources changed during staging")
                (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
                stage.rename(root)
    return root, manifest


def bind_view(spec, root, manifest):
    for stage in spec["stages"]:
        if stage["mode"] == "sft" and "local_recipe" in stage:
            continue
        if stage["mode"] in ("tokenizer", "base", "sft"):
            name, option = ("dialogue", "--sft-dataset-path") if stage["mode"] == "sft" else ("base", "--dataset-path")
            args = stage["args"]
            args[args.index(f"{option}=data/{name}")] = f"{option}={root / name}"
    spec["parquet_view"] = dict(directory=str(root), **manifest)
