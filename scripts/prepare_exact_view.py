"""Opt-in offline train deduplication with verified, reusable Parquet shard results."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata

from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from eval.fixed_scoring import sha256_file
from nanochat.training_routes.admission import parse_training_row, prompt_key, questions
from scripts.text_inventory import COLUMNS, files, fingerprints, identities, verify_view
from tasks.lccc import classify_lccc_turns


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _seal(path, record):
    path.write_text(json.dumps(dict(record, checksum=_digest(record)), sort_keys=True,
                               ensure_ascii=False, allow_nan=False), encoding="utf8")


def _read(path):
    record = parse_training_row(path.read_bytes())
    if record.pop("checksum", None) != _digest(record):
        raise ValueError(f"Invalid receipt checksum in {path}")
    return record


def _sources(source, *, base_only=False):
    shards = files(source, base_only=base_only)
    for name, split, path in shards:
        if not path.is_relative_to(source / name / split) or path.resolve() != path:
            raise ValueError(f"Require explicit split directories without links: {path}")
    # The training representatives must precede all validation decisions.
    return sorted(shards, key=lambda item: item[1] != "train")


def _row(name, value, behavior, counts):
    if name == "base":
        keys = (prompt_key(value),)
        signature = hashlib.sha256(b"base\0" + value.encode()).digest()
    else:
        if behavior is not None and behavior not in ("answer", "clarify", "refuse"):
            raise ValueError("Invalid expected_behavior, expected answer, clarify, refuse or null")
        decision = classify_lccc_turns(value)
        if decision["status"] != "accepted":
            raise ValueError(f"Unusable dialogue: {decision['reason_code']}")
        counts["odd_tail_removed"] += len(value) % 2
        keys = tuple(questions(decision["messages"]))
        # Keep distinct answers and supervision labels. Exclude the unanswered tail.
        signature = bytes.fromhex(_digest([name, value[:decision["retained_turns"]], behavior]))
    return keys, signature


def _check_columns(schema, name, path):
    column = COLUMNS[name]
    if schema.get_field_index(column) < 0:
        raise ValueError(f"Missing or duplicate {column} column in {path}")
    if name == "dialogue" and schema.names.count("expected_behavior") > 1:
        raise ValueError(f"Duplicate expected_behavior column in {path}")


def _filter(path, part, name, split, db, excluded, blocked, test_keys):
    counts = Counter(rows=0, kept=0)
    mask = bytearray()
    column = COLUMNS[name]
    with pq.ParquetFile(path) as shard, (part / "keys.bin").open("wb") as signatures, (
            part / "prompts.sha256").open("wb") as prompts:
        schema = shard.schema_arrow
        _check_columns(schema, name, path)
        dtype = schema.field(column).type
        if not shard.metadata.num_rows or not (
            pa.types.is_string(dtype) or pa.types.is_large_string(dtype) if name == "base"
            else pa.types.is_list(dtype) and pa.types.is_string(dtype.value_type)
        ):
            raise ValueError(f"Invalid {column} schema or empty shard in {path}")
        columns = [column]
        if name == "dialogue" and "expected_behavior" in schema.names:
            columns.append("expected_behavior")
        for batch in shard.iter_batches(columns=columns, batch_size=2048, use_threads=False):
            for row in batch.to_pylist():
                counts["rows"] += 1
                try:
                    keys, signature = _row(name, row[column], row.get("expected_behavior"), counts)
                except ValueError as exc:
                    raise ValueError(f"{path} row {counts['rows']}: {exc}") from exc
                if split == "test":
                    keep = True
                elif not test_keys.isdisjoint(keys):
                    raise ValueError(f"Test overlaps {split} data: {path} row {counts['rows']}")
                elif split == "train":
                    if not excluded.isdisjoint(keys):
                        raise ValueError(f"Development prompt in training data: {path} row {counts['rows']}")
                    keep = db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (signature,)).rowcount
                    if keep:
                        signatures.write(signature)
                    else:
                        counts["exact_duplicates"] += 1
                else:
                    keep = blocked.isdisjoint(keys)
                    if keep:
                        blocked.update(keys)
                    else:
                        counts["overlap"] += 1
                mask.append(keep)
                if keep:
                    counts["kept"] += 1
                    for key in keys:
                        prompts.write(key.hex().encode("ascii") + b"\n")
        if len(mask) != shard.metadata.num_rows:
            raise ValueError(f"Incomplete Parquet read: {path}")
        target = part / "rows.parquet"
        if counts["kept"] == len(mask):
            shutil.copyfile(path, target)  # Preserve original row groups if unchanged.
        elif counts["kept"]:
            offset = 0
            with pq.ParquetWriter(target, schema) as writer:
                for batch in shard.iter_batches(batch_size=2048, use_threads=False):
                    keep = mask[offset:offset + batch.num_rows]
                    offset += batch.num_rows
                    if any(keep):
                        writer.write_batch(batch.filter(pa.array(keep, type=pa.uint8()).cast(pa.bool_())))
    return counts


def _part_files(part):
    if part.is_symlink() or any(f.is_symlink() or not f.is_file() for f in part.iterdir()):
        raise ValueError(f"Unexpected shard files in {part}")
    return {f.name: sha256_file(f) for f in part.iterdir() if f.name != "receipt.json"}


def _snapshot(source, dest, expected):
    # Work only from bytes whose fingerprint is already bound to the cache.
    # A transient source edit must never poison a reusable shard.
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    if sha256_file(dest) != expected:
        raise ValueError(f"Parquet sources changed during staging: {source}")
    return dest


def _prepare_part(work, index, relative, source, expected, name, split, db, excluded, blocked, test_keys):
    part = work / f"{index:08d}"
    binding = [work.name, index, relative]
    if part.exists() or part.is_symlink():
        payload = _part_files(part)
        receipt = _read(part / "receipt.json")
        if receipt["binding"] != binding or receipt["payload"] != payload:
            raise ValueError(f"Cached shard changed: {relative}")
        counts = receipt["counts"]
        if split == "train":
            # Hash the exact bytes consumed by SQLite, not just the prior path scan.
            def verified_keys(keys):
                digest = hashlib.sha256()
                for _ in range(counts["kept"]):
                    key = keys.read(32)
                    if len(key) != 32:
                        raise ValueError(f"Incomplete key stream for {relative}")
                    digest.update(key)
                    yield (key,)
                if keys.read(1) or digest.hexdigest() != payload["keys.bin"]:
                    raise ValueError(f"Cached key stream changed: {relative}")

            with (part / "keys.bin").open("rb") as keys:
                try:
                    db.executemany("INSERT INTO seen VALUES (?)", verified_keys(keys))
                except sqlite3.IntegrityError as error:
                    raise ValueError(f"Duplicate cached training key: {relative}") from error
    else:
        with TemporaryDirectory(dir=work) as temp:
            stage = Path(temp) / "part"
            stage.mkdir()
            if split == "train":
                source = _snapshot(source, Path(temp) / relative, expected)
            counts = _filter(source, stage, name, split, db, excluded, blocked, test_keys)
            receipt = dict(binding=binding, counts=counts, payload=_part_files(stage))
            _seal(stage / "receipt.json", receipt)
            stage.rename(part)
    return part, receipt


def _build(source, work, temp, shards, excluded, identity):
    # Only held-out keys live in memory. Never trust a persistent SQLite index
    # after a crash. Rebuild it from each committed, checksummed key stream.
    held, test_keys = set(), set()
    for name, split, path in shards:
        if split != "train":
            relative = path.relative_to(source).as_posix()
            copy = _snapshot(path, temp / relative, identity["raw"][relative])
            _check_columns(pq.read_schema(copy), name, path)
            target = held if split == "val" else test_keys
            target.update(key for row in identities(copy, name, Counter()) for key in row)
    if test_keys & excluded:
        raise ValueError("Test overlaps model-selection development data")
    blocked = set(excluded)
    stage = temp / "view"
    stage.mkdir()
    stats = {f"{name}/{split}": Counter() for name, split, _ in shards}
    outputs, reports = {}, {}
    inventory = hashlib.sha256()
    # SQLite is a disposable index. Keep random I/O off WSL's mounted source drive.
    # Only verified shard receipts survive a restart. Never move the final rename off-volume.
    with (TemporaryDirectory(prefix="nanochat-exact-") as scratch,
          closing(sqlite3.connect(Path(scratch) / "seen.sqlite")) as db,
          (stage / "training.sha256").open("wb") as out):
        db.execute("PRAGMA cache_size = -131072")
        db.execute("PRAGMA journal_mode = OFF")  # no in-place rollback; discard on any failure
        db.execute("CREATE TABLE seen (sig BLOB PRIMARY KEY) WITHOUT ROWID")
        for index, (name, split, path) in enumerate(shards):
            relative = path.relative_to(source).as_posix()
            current = path if split == "train" else temp / relative
            part, info = _prepare_part(work, index, relative, current, identity["raw"][relative],
                                       name, split, db, excluded, blocked, test_keys)
            db.commit()
            reports[relative] = info["counts"]
            stats[f"{name}/{split}"].update(info["counts"])
            if info["counts"]["kept"]:
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(part / "rows.parquet", target)
                outputs[relative] = info["payload"]["rows.parquet"]
            digest = hashlib.sha256()
            with (part / "prompts.sha256").open("rb") as keys:
                for line in keys:
                    digest.update(line)
                    if split == "test":
                        continue
                    inventory.update(line)
                    out.write(line)
                    key = bytes.fromhex(line.decode("ascii"))
                    if key in held:
                        blocked.add(key)
            if digest.hexdigest() != info["payload"]["prompts.sha256"]:
                raise ValueError(f"Inventory changed while staging {relative}")
    if any(not counter["kept"] for counter in stats.values()):
        raise ValueError("No independent training/validation rows remain")
    manifest = dict(identity=identity, stats=stats, per_shard=reports,
                    shards=outputs, inventory_digest=inventory.hexdigest())
    verify_view(stage, manifest)
    _seal(stage / "manifest.json", manifest)
    return stage, manifest


def prepare_exact_view(source, cache, cases, *, base_only=False):
    """Return a directory and manifest compatible with scripts.text_inventory.bind_view."""
    source, cache = Path(source).resolve(), Path(cache).resolve()
    if cache.is_relative_to(source) or source.is_relative_to(cache):
        raise ValueError("Use a cache outside the input tree")
    excluded = set()
    for case in cases:
        keys = list(questions(case["messages"]))
        if not keys:
            raise ValueError("Missing development prompt")
        excluded.update(keys)
    shards = _sources(source, base_only=base_only)
    raw = {p.relative_to(source).as_posix(): sha256_file(p) for _, _, p in shards}
    identity = dict(version="exact-pairs-v2", arrow=pa.__version__, unicode=unicodedata.unidata_version,
                    raw=raw, dev=sorted(k.hex() for k in excluded))
    if base_only:
        identity["base_only"] = True
    key = _digest(identity)
    cache.mkdir(parents=True, exist_ok=True)
    root, work = cache / key, cache / f".parts-{key}"
    lock = cache / f".{key}.lock"
    if lock.is_symlink():
        raise ValueError("Unexpected cache lock link")
    with FileLock(str(lock)):
        if root.is_symlink() or work.is_symlink():
            raise ValueError("Unexpected cache link")
        with TemporaryDirectory(dir=cache) as temp:
            if root.exists():
                if any(path.is_symlink() for path in root.rglob("*")):
                    raise ValueError("Unexpected link in published data")
                manifest = _read(root / "manifest.json")
                if manifest["identity"] != identity:
                    raise ValueError("View identity mismatch")
                verify_view(root, manifest)
                stage = None
            else:
                work.mkdir(exist_ok=True)
                stage, manifest = _build(source, work, Path(temp), shards, excluded, identity)
            if _sources(source, base_only=base_only) != shards or fingerprints(source, base_only=base_only) != raw:
                raise ValueError("Parquet sources changed during staging")
            if stage is not None:
                stage.rename(root)
    return root, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("configs/training/formal_cycle.json"),
                        help="Local plan with development suite paths and pinned SHA-256 digests")
    args = parser.parse_args(argv)
    plan = parse_training_row(args.plan.read_bytes())
    from scripts.launch_text import check_inputs
    cases = check_inputs(plan, check_parquet=False)
    if not cases:
        parser.error("No development cases in plan")
    root, manifest = prepare_exact_view(args.source, args.cache, cases)
    print(json.dumps(dict(directory=str(root), stats=manifest["stats"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
