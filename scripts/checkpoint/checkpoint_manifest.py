"""
Checkpoint manifest for nanochat.

This is the first layer of checkpoint export/import hygiene: inspect the native
nanochat checkpoint tree without loading tensors, then write a portable JSON
manifest that records available sources, model tags, steps, metadata and file
presence. Later converters can consume this instead of guessing directory names.
"""

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

from nanochat.runtime.checkpoint_identity import (
    CONVERSION_METHOD_KEY,
    PARENT_CHECKPOINT_KEY,
)
from nanochat.runtime.checkpoint_manager import (
    normalize_checkpoint_metadata_for_state_dict,
    resolve_checkpoint_tag_directory,
)
from nanochat.runtime.checkpoint_metadata import normalize_checkpoint_metadata
from nanochat.common import safe_torch_load
from nanochat.runtime.paths import default_base_dir as project_default_base_dir

LOGGER = logging.getLogger(__name__)

SOURCE_DIRS = {
    "base": "base_checkpoints",
    "mid": "mid_checkpoints",
    "sft": "chatsft_checkpoints",
    "dpo": "chatdpo_checkpoints",
    "rl": "chatrl_checkpoints",
}

MODEL_RE = re.compile(r"model_(\d+)\.pt$")
META_RE = re.compile(r"meta_(\d+)\.json$")
OPTIM_RE = re.compile(r"optim_(\d+)_rank(\d+)\.pt$")
LAYOUT_RE = re.compile(r"layout_(\d+)\.json$")


def default_base_dir():
    return project_default_base_dir()


def utc_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _stat_identity(stat):
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def sha256_file_with_stat(path, *, chunk_size=1024 * 1024):
    """Return a SHA-256 and reject a file that changes during hashing."""
    path = Path(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        before = os.fstat(handle.fileno())
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    path_after = path.stat()
    if not (_stat_identity(before) == _stat_identity(after) == _stat_identity(path_after)):
        raise RuntimeError(f"file changed while hashing: {path}")
    return digest.hexdigest(), after


def sha256_file(path, *, chunk_size=1024 * 1024):
    """Return a stable streaming SHA-256 without loading an artifact in memory."""
    return sha256_file_with_stat(path, chunk_size=chunk_size)[0]


def canonical_payload_sha256(payload, *, exclude=()):
    """Fingerprint a JSON payload independently of whitespace and key order."""
    if not isinstance(payload, dict):
        raise TypeError("fingerprinted payload must be an object")
    excluded = set(exclude)
    canonical = json.dumps(
        {key: value for key, value in payload.items() if key not in excluded},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def require_sha256(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def validate_artifact_paths(*, inputs=(), outputs=(), overwrite=False):
    """Resolve aliases, reject overlaps, and preflight immutable outputs."""
    canonical_inputs = {
        Path(path).expanduser().resolve(strict=False) for path in inputs if path is not None
    }
    canonical_outputs = [
        Path(path).expanduser().resolve(strict=False) for path in outputs if path is not None
    ]
    if len(set(canonical_outputs)) != len(canonical_outputs):
        raise ValueError("artifact output paths must be distinct")
    conflicts = sorted(str(path) for path in canonical_outputs if path in canonical_inputs)
    if conflicts:
        raise ValueError("artifact output path would overwrite an input: " + ", ".join(conflicts))
    for path in canonical_outputs:
        if path.exists() and path.is_dir():
            raise ValueError(f"artifact output target is a directory: {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"artifact output already exists (pass --overwrite to replace it): {path}"
            )
    return canonical_outputs


def stage_bytes(path, payload):
    """Durably stage bytes beside their final artifact path."""
    path = Path(path).expanduser().resolve(strict=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.tmp-",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return temporary_path
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _same_inode(path, expected_stat):
    try:
        current = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    return (current.st_dev, current.st_ino) == (
        expected_stat.st_dev,
        expected_stat.st_ino,
    )


def _backup_existing(path):
    """Create a private hard-link backup for overwrite rollback."""
    while True:
        descriptor, backup_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.backup-",
        )
        os.close(descriptor)
        backup = Path(backup_name)
        backup.unlink()
        try:
            os.link(path, backup, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except FileExistsError:
            continue
        return backup


def publish_staged_artifacts(staged_artifacts, *, overwrite=False):
    """Publish fully staged artifacts with race-safe no-replace semantics.

    In the default mode hard-link publication is atomic and cannot overwrite a
    destination created after preflight. If a later artifact loses a race,
    artifacts published by this call are rolled back while their staging links
    still authenticate ownership.
    """
    staged = []
    for temporary, destination in staged_artifacts:
        temporary = Path(temporary).expanduser().resolve(strict=True)
        destination = Path(destination).expanduser().resolve(strict=False)
        staged.append(
            {
                "temporary": temporary,
                "destination": destination,
                "temporary_stat": temporary.stat(follow_symlinks=False),
                "backup": None,
                "published": False,
            }
        )
    destinations = [entry["destination"] for entry in staged]
    if len(set(destinations)) != len(destinations):
        raise ValueError("staged artifact destinations must be distinct")

    preserve_backups = False
    publish_complete = False
    try:
        for entry in staged:
            temporary = entry["temporary"]
            destination = entry["destination"]
            if overwrite:
                entry["backup"] = _backup_existing(destination)
                os.replace(temporary, destination)
            else:
                try:
                    os.link(temporary, destination)
                except FileExistsError as exc:
                    raise FileExistsError(
                        "artifact output already exists "
                        f"(pass --overwrite to replace it): {destination}"
                    ) from exc
            entry["published"] = True
        for directory in {entry["destination"].parent for entry in staged}:
            try:
                directory_fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError as exc:
                LOGGER.debug("directory fsync unavailable for %s: %s", directory, exc)
        publish_complete = True
        for entry in staged:
            backup = entry["backup"]
            if backup is not None:
                backup.unlink(missing_ok=True)
                entry["backup"] = None
    except BaseException as publish_error:
        if publish_complete:
            raise
        preserve_backups = True
        rollback_errors = []
        for entry in reversed(staged):
            temporary = entry["temporary"]
            destination = entry["destination"]
            backup = entry["backup"]
            try:
                if entry["published"]:
                    if not _same_inode(destination, entry["temporary_stat"]):
                        rollback_errors.append(
                            f"{destination}: destination changed during rollback"
                        )
                    elif backup is None:
                        destination.unlink()
                    else:
                        os.replace(backup, destination)
                        entry["backup"] = None
                temporary.unlink(missing_ok=True)
            except OSError as exc:
                rollback_errors.append(f"{destination}: {exc}")
        if not rollback_errors:
            for entry in staged:
                backup = entry["backup"]
                if backup is not None:
                    try:
                        backup.unlink(missing_ok=True)
                        entry["backup"] = None
                    except OSError as exc:
                        rollback_errors.append(f"{backup}: {exc}")
        if rollback_errors:
            recovery = [
                str(entry["backup"])
                for entry in staged
                if entry["backup"] is not None and entry["backup"].exists()
            ]
            note = (
                "; retained recovery backups: " + ", ".join(recovery)
                if recovery
                else "; no recovery backup is available"
            )
            raise RuntimeError(
                "artifact publication failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
                + note
            ) from publish_error
        preserve_backups = False
        raise
    finally:
        for entry in staged:
            entry["temporary"].unlink(missing_ok=True)
            backup = entry["backup"]
            if backup is not None and not preserve_backups:
                with contextlib.suppress(OSError):
                    backup.unlink(missing_ok=True)


def atomic_write_text(path, text, *, encoding="utf-8", overwrite=False):
    """Durably write text and atomically publish it without silent replace."""
    path = Path(path).expanduser().resolve(strict=False)
    validate_artifact_paths(outputs=(path,), overwrite=overwrite)
    temporary_path = stage_bytes(path, text.encode(encoding))
    publish_staged_artifacts(
        ((temporary_path, path),),
        overwrite=overwrite,
    )


def file_record(path, *, include_sha256=False):
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    digest = None
    if include_sha256:
        digest, stat = sha256_file_with_stat(path)
    else:
        stat = path.stat()
    record = {
        "path": str(path),
        "exists": True,
        "bytes": stat.st_size,
        "mtime": dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
    }
    if include_sha256:
        assert digest is not None
        record["sha256"] = digest
        record["stat_identity"] = {
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
        }
    return record


def read_json(path):
    try:
        path = Path(path)
        with open(path, "rb") as handle:
            before = os.fstat(handle.fileno())
            payload = handle.read()
            after = os.fstat(handle.fileno())
        path_after = path.stat()
        if not (_stat_identity(before) == _stat_identity(after) == _stat_identity(path_after)):
            raise RuntimeError(f"metadata changed while reading: {path}")
        return json.loads(payload.decode("utf-8")), None
    except FileNotFoundError:
        return None, "missing metadata json"
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"invalid metadata json: {exc}"


def scalar_metrics(meta):
    if not isinstance(meta, dict):
        return {}
    metrics = {}
    for key, value in meta.items():
        if key in {
            "val_bpb",
            "core_metric",
            "chatcore_metric",
            "chinese_gate_metric",
            "chatcore",
            "step",
        } and (isinstance(value, (int, float, str, bool)) or value is None):
            metrics[key] = value
    return metrics


def collect_steps(tag_dir):
    steps = set()
    optimizer_ranks = {}
    layout_steps = set()
    if not tag_dir.exists():
        return [], optimizer_ranks, layout_steps
    for child in tag_dir.iterdir():
        model_match = MODEL_RE.match(child.name)
        meta_match = META_RE.match(child.name)
        optim_match = OPTIM_RE.match(child.name)
        layout_match = LAYOUT_RE.match(child.name)
        if model_match:
            steps.add(int(model_match.group(1)))
        elif meta_match:
            steps.add(int(meta_match.group(1)))
        elif optim_match:
            step = int(optim_match.group(1))
            rank = int(optim_match.group(2))
            steps.add(step)
            optimizer_ranks.setdefault(step, []).append(rank)
        elif layout_match:
            step = int(layout_match.group(1))
            steps.add(step)
            layout_steps.add(step)
    return sorted(steps), optimizer_ranks, layout_steps


def inspect_step(tag_dir, step, optimizer_ranks, layout_steps):
    problems = []
    model_path = tag_dir / f"model_{step:06d}.pt"
    meta_path = tag_dir / f"meta_{step:06d}.json"
    model_file = file_record(model_path)
    meta_file = file_record(meta_path)
    if not model_file["exists"]:
        problems.append("missing model pt")
    meta, meta_error = read_json(meta_path)
    raw_meta = meta
    vocab_layout_verified = False
    metadata_valid = False
    if meta_error:
        problems.append(meta_error)
        meta = {}
    else:
        try:
            meta = normalize_checkpoint_metadata(meta, source=str(meta_path))
            metadata_valid = True
        except (TypeError, ValueError) as exc:
            problems.append(f"invalid model metadata: {exc}")
            meta = meta if isinstance(meta, dict) else {}
    if (
        model_file["exists"]
        and metadata_valid
        and isinstance(raw_meta, dict)
        and isinstance(raw_meta.get("model_config"), dict)
    ):
        try:
            model_state = safe_torch_load(model_path, map_location="meta")
            meta = normalize_checkpoint_metadata_for_state_dict(
                raw_meta,
                model_state,
                source=str(meta_path),
            )
            vocab_layout_verified = True
        except Exception as exc:
            problems.append(f"invalid checkpoint vocabulary layout: {exc}")
    elif model_file["exists"] and metadata_valid:
        problems.append("checkpoint metadata has no model_config")
    rank_ids = sorted(optimizer_ranks.get(step, []))
    optimizer_files = [
        file_record(tag_dir / f"optim_{step:06d}_rank{rank}.pt") for rank in rank_ids
    ]
    layout_file = None
    if step in layout_steps:
        layout_file = file_record(tag_dir / f"layout_{step:06d}.json")
    return {
        "step": step,
        "ok": not problems,
        "problems": problems,
        "files": {
            "model": model_file,
            "meta": meta_file,
            "optimizers": optimizer_files,
            "layout": layout_file,
        },
        "model_config": meta.get("model_config"),
        "vocab_layout_verified": vocab_layout_verified,
        PARENT_CHECKPOINT_KEY: meta.get(PARENT_CHECKPOINT_KEY),
        CONVERSION_METHOD_KEY: meta.get(CONVERSION_METHOD_KEY),
        "user_config": meta.get("user_config"),
        "metrics": scalar_metrics(meta),
    }


def inspect_tag(source_dir, model_tag, step=None):
    try:
        tag_dir = Path(resolve_checkpoint_tag_directory(source_dir, model_tag))
    except (FileNotFoundError, ValueError) as exc:
        tag_dir = source_dir / str(model_tag)
        return {
            "model_tag": model_tag,
            "path": str(tag_dir),
            "ok": False,
            "problems": [str(exc)],
            "steps": [],
        }
    problems = []
    if not tag_dir.exists():
        return {
            "model_tag": model_tag,
            "path": str(tag_dir),
            "ok": False,
            "problems": ["missing model tag directory"],
            "steps": [],
        }
    steps, optimizer_ranks, layout_steps = collect_steps(tag_dir)
    if step is not None:
        steps = [step]
    if not steps:
        problems.append("no checkpoint steps found")
    step_entries = [inspect_step(tag_dir, item, optimizer_ranks, layout_steps) for item in steps]
    problems.extend(problem for entry in step_entries for problem in entry["problems"])
    return {
        "model_tag": model_tag,
        "path": str(tag_dir),
        "ok": not problems,
        "problems": problems,
        "steps": step_entries,
    }


def inspect_source(base_dir, source, model_tag=None, step=None):
    source_dir = Path(base_dir) / SOURCE_DIRS[source]
    problems = []
    if not source_dir.exists():
        return {
            "source": source,
            "path": str(source_dir),
            "ok": False,
            "problems": ["missing source checkpoint directory"],
            "models": [],
        }
    if model_tag:
        model_tags = [model_tag]
    else:
        model_tags = sorted(child.name for child in source_dir.iterdir() if child.is_dir())
    if not model_tags:
        problems.append("no model tag directories found")
    models = [inspect_tag(source_dir, tag, step=step) for tag in model_tags]
    problems.extend(problem for model in models for problem in model["problems"])
    return {
        "source": source,
        "path": str(source_dir),
        "ok": not problems,
        "problems": problems,
        "models": models,
    }


def build_manifest(base_dir, sources, model_tag=None, step=None):
    if isinstance(sources, str):
        sources = parse_sources(sources)
    source_names = list(SOURCE_DIRS) if sources == ["all"] else sources
    entries = [
        inspect_source(base_dir, source, model_tag=model_tag, step=step) for source in source_names
    ]
    problems = [problem for entry in entries for problem in entry["problems"]]
    return {
        "schema": "nanochat.checkpoint_manifest.v1",
        "generated_at": utc_now(),
        "base_dir": str(base_dir),
        "ok": not problems,
        "problems": problems,
        "sources": entries,
    }


def manifest_artifact_paths(manifest):
    """Yield every checkpoint artifact read while constructing a manifest."""
    for source in manifest.get("sources", []):
        for model in source.get("models", []):
            for step in model.get("steps", []):
                for value in step.get("files", {}).values():
                    records = value if isinstance(value, list) else (value,)
                    for record in records:
                        if isinstance(record, dict) and record.get("exists") and record.get("path"):
                            yield record["path"]


def discover_manifest_artifact_paths(base_dir, sources, model_tag=None, step=None):
    """Enumerate selected checkpoint files without loading tensor payloads."""
    if isinstance(sources, str):
        sources = parse_sources(sources)
    source_names = list(SOURCE_DIRS) if sources == ["all"] else sources
    for source in source_names:
        source_dir = Path(base_dir) / SOURCE_DIRS[source]
        if not source_dir.is_dir():
            continue
        tag_dirs = (
            [Path(resolve_checkpoint_tag_directory(source_dir, model_tag))]
            if model_tag is not None
            else sorted(child for child in source_dir.iterdir() if child.is_dir())
        )
        for tag_dir in tag_dirs:
            if not tag_dir.is_dir():
                continue
            for child in tag_dir.iterdir():
                matches = (
                    MODEL_RE.match(child.name),
                    META_RE.match(child.name),
                    OPTIM_RE.match(child.name),
                    LAYOUT_RE.match(child.name),
                )
                matched_step = next(
                    (int(match.group(1)) for match in matches if match is not None),
                    None,
                )
                if matched_step is not None and (step is None or matched_step == step):
                    yield child


def parse_sources(raw):
    values = [value.strip() for value in raw.split(",") if value.strip()]
    if not values:
        raise argparse.ArgumentTypeError("source list cannot be empty")
    valid = set(SOURCE_DIRS) | {"all"}
    unknown = [value for value in values if value not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown sources: {unknown}; valid sources: {sorted(valid)}"
        )
    if "all" in values and len(values) > 1:
        raise argparse.ArgumentTypeError("'all' cannot be combined with explicit sources")
    return values


def main():
    parser = argparse.ArgumentParser(
        description="Inspect nanochat checkpoints and write a JSON manifest"
    )
    parser.add_argument(
        "--base-dir", type=str, default=default_base_dir(), help="NANOCHAT_BASE_DIR to inspect"
    )
    parser.add_argument(
        "--source", type=parse_sources, default=["all"], help="all or comma-separated base,sft,rl"
    )
    parser.add_argument(
        "--model-tag", type=str, default=None, help="optional checkpoint model tag filter"
    )
    parser.add_argument("--step", type=int, default=None, help="optional checkpoint step filter")
    parser.add_argument("--output", type=str, default="", help="write manifest JSON to this path")
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if any selected checkpoint is missing or incomplete",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing manifest atomically"
    )
    args = parser.parse_args()

    output_path = None
    if args.output:
        (output_path,) = validate_artifact_paths(
            inputs=discover_manifest_artifact_paths(
                args.base_dir,
                args.source,
                model_tag=args.model_tag,
                step=args.step,
            ),
            outputs=(args.output,),
            overwrite=args.overwrite,
        )
    manifest = build_manifest(args.base_dir, args.source, model_tag=args.model_tag, step=args.step)
    indent = 2 if args.pretty else None
    payload = json.dumps(manifest, ensure_ascii=False, indent=indent)
    if args.output:
        (output_path,) = validate_artifact_paths(
            inputs=manifest_artifact_paths(manifest),
            outputs=(output_path,),
            overwrite=args.overwrite,
        )
        atomic_write_text(output_path, payload + "\n", overwrite=args.overwrite)
    else:
        print(payload)
    if args.strict and not manifest["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
