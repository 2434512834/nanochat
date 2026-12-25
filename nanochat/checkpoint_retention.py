"""Read-only retention and capacity planning."""

import re
import shutil
from pathlib import Path

from nanochat.checkpoint_manager import (
    CheckpointError, _CHECKPOINT_FAMILIES, _checkpoint_filenames,
    _parse_checkpoint_metadata, _read_metadata, _verify_candidate_checkpoint,
)
from nanochat.disk_preflight import target_filesystem
from nanochat.training_routes.admission import parse_training_json


def plan_checkpoint_retention(checkpoint_dir, *, run_root, keep_recent=2,
                              future_versions=0, future_version_bytes=None,
                              reserve_bytes=64 * 1024 * 1024):
    """Read-only retention and capacity plan for one checkpoint series.

    References are searched throughout ``run_root``. The plan never deletes
    files; callers must not treat references outside that scope as discovered.
    """
    for name, value in (("keep_recent", keep_recent), ("future_versions", future_versions),
                        ("reserve_bytes", reserve_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if future_version_bytes is not None and (type(future_version_bytes) is not int
                                             or future_version_bytes <= 0):
        raise ValueError("future_version_bytes must be a positive integer")
    directory = Path(checkpoint_dir).resolve(strict=True)
    scope = Path(run_root).resolve(strict=True)
    if not directory.is_dir() or not directory.is_relative_to(scope):
        raise ValueError("checkpoint_dir must be a directory within run_root")
    if Path(checkpoint_dir).is_symlink() or Path(run_root).is_symlink():
        raise CheckpointError("retention paths must not be symbolic links")

    def reference_ids(value, *, sources_only=False):
        if isinstance(value, dict):
            for key, item in value.items():
                if ((key in {"source_checkpoint_id", "parent_checkpoint_id", "sft_parent_id"} or
                     (key == "checkpoint_id" and not sources_only))
                        and isinstance(item, str)):
                    yield item
                # Only a manifest's root checkpoint_id is its own identity.
                # Nested stage source, reference model and teacher IDs are dependencies.
                yield from reference_ids(item)
        elif isinstance(value, list):
            for item in value:
                yield from reference_ids(item, sources_only=sources_only)

    # A malformed JSON record could hide a downstream reference. Fail closed.
    referenced = set()
    for path in scope.rglob("*.json"):
        if "tokenizers" in path.relative_to(scope).parts:
            continue
        if path.is_relative_to(directory / "quarantine") or any(
                parent.name == "quarantine" and parent.parent.parent.name in _CHECKPOINT_FAMILIES
                for parent in path.parents if parent.is_relative_to(scope)):
            continue  # Rejected snapshots can contain unreadable metadata and stale references.
        if path.is_symlink():
            raise CheckpointError(f"reference file is a symbolic link: {path}")
        if path.parent == directory and re.fullmatch(r"meta_\d+\.json", path.name):
            continue
        try:
            if re.fullmatch(r"meta_\d+\.json", path.name):
                data = _parse_checkpoint_metadata(path.read_text(encoding="utf-8"))
            else:
                data = parse_training_json(path.read_bytes())
        except (OSError, ValueError) as error:
            raise CheckpointError(f"cannot inspect retention reference {path}: {error}") from error
        referenced.update(reference_ids(data, sources_only=bool(re.fullmatch(r"meta_\d+\.json", path.name))))

    labels_path = directory / "labels.json"
    if labels_path.is_file():
        if labels_path.is_symlink():
            raise CheckpointError("checkpoint labels are a symbolic link")
        try:
            labels = parse_training_json(labels_path.read_bytes())
        except (OSError, ValueError) as error:
            raise CheckpointError(f"cannot read checkpoint labels: {error}") from error
        if not isinstance(labels, dict) or labels.get("version") != 1:
            raise CheckpointError("checkpoint labels have an invalid schema")
        referenced.update(reference_ids(labels))

    entries = []
    published = set()
    for path in directory.glob("meta_*.json"):
        match = re.fullmatch(r"meta_(\d+)\.json", path.name)
        if not match:
            raise CheckpointError(f"unexpected checkpoint metadata filename: {path.name}")
        step = int(match[1])
        metadata = _read_metadata(directory, step)
        referenced.update(reference_ids(metadata, sources_only=True))
        if metadata.get("checkpoint_format_version") != 2:
            raise CheckpointError("retention planning requires v2 checkpoint manifests")
        names = [path.name, *(_checkpoint_filenames(step, metadata["optimizer_ranks"]))]
        published.update(names)
        size = 0
        for name in names:
            member = directory / name
            if member.is_symlink() or not member.is_file():
                raise CheckpointError(f"checkpoint member is missing or unsafe: {member}")
            size += member.stat().st_size
        try:
            _verify_candidate_checkpoint(directory, step, purpose="resume")
            valid = True
        except CheckpointError:
            valid = False
        entries.append({"step": step, "checkpoint_id": metadata["checkpoint_id"],
                        "kind": metadata.get("checkpoint_kind"),
                        "bytes": size, "valid_resume": valid})
    if not entries:
        raise FileNotFoundError(f"no published checkpoints in {directory}")

    entries.sort(key=lambda row: row["step"])
    newest = {row["step"] for row in entries[-max(keep_recent, 1):]}
    healthy = [row["step"] for row in entries if row["valid_resume"]]
    rollback = set(healthy[-max(keep_recent, 1):])
    incomplete = sorted(path.name for path in directory.iterdir()
                        if path.name not in published and
                        re.fullmatch(r"(?:model_\d+\.pt|optim_\d+_rank\d+\.pt|\.step_\d+-.+)", path.name))
    # The campaign reads the first SFT metadata to verify which Base checkpoint
    # started the run. Later SFT saves can name an SFT checkpoint as their source.
    campaign_sft = (directory.parent.name == "chatsft_checkpoints"
                    and (directory.parent.parent / "run_manifest.json").is_file())
    source_step = entries[0]["step"] if campaign_sft else None
    for row in entries:
        reasons = []
        if row["step"] in newest:
            reasons.append("recent")
        if row["step"] in rollback and row["step"] not in newest:
            reasons.append("healthy_rollback")
        if row["kind"] in {"best", "final", "milestone", "recovery"}:
            reasons.append(row["kind"])
        if incomplete or not entries[-1]["valid_resume"]:
            reasons.append("pending_or_unverified_publication")
        if row["step"] == source_step:
            reasons.append("sft_base_source")
        if row["checkpoint_id"] in referenced:
            reasons.append("referenced")
        if not row["valid_resume"]:
            reasons.append("not_verified_resumable")
        row["retained_reasons"] = reasons
        row["eligible_for_manual_cleanup"] = not reasons
    snapshot_bytes = sum(path.stat().st_size for path in (directory / "tokenizers").glob("*.json")
                         if path.is_file() and not path.is_symlink())
    existing_bytes = snapshot_bytes + sum(row["bytes"] for row in entries)
    eligible_bytes = sum(row["bytes"] for row in entries if row["eligible_for_manual_cleanup"])
    estimated_version_bytes = (future_version_bytes if future_version_bytes is not None
                               else int(max(row["bytes"] for row in entries) * 1.25)
                                    + 16 * 1024 * 1024)
    free_bytes = shutil.disk_usage(target_filesystem(directory)).free
    future_bytes = future_versions * estimated_version_bytes
    return {
        "checkpoint_dir": str(directory), "reference_scope": str(scope),
        "entries": entries, "existing_bytes": existing_bytes,
        "eligible_bytes": eligible_bytes,
        "retained_bytes": existing_bytes - eligible_bytes,
        "tokenizer_snapshot_bytes": snapshot_bytes,
        "future_versions": future_versions,
        "estimated_version_bytes": estimated_version_bytes,
        "future_bytes": future_bytes, "reserve_bytes": reserve_bytes,
        "filesystem_free_bytes": free_bytes,
        "fits_without_cleanup": free_bytes >= future_bytes + reserve_bytes,
        "fits_after_manual_cleanup": free_bytes + eligible_bytes >= future_bytes + reserve_bytes,
        "incomplete_or_in_progress": incomplete,
        "last_healthy_step": healthy[-1] if healthy else None,
        "dry_run": True,
    }
