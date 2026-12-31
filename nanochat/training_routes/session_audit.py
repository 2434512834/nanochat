"""Optional cross-stage checks over the actual frozen BASE and SFT shards."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from data.document_identity import LINEAGE_COLUMNS
from data.session_identity import SESSION_VERSION
from .admission import SplitGuard
from .data_exposure import check_sources, require_test_independence


def enabled(spec):
    if "session_isolation" not in spec:
        return False
    if spec["session_isolation"] != SESSION_VERSION:
        raise ValueError("Unknown session isolation version")
    return True


def configure(spec, requested=False):
    options = spec.get("training_ops", {}).get("data_quality") or {}
    if not isinstance(options, dict) or type(options.get("session_isolation", False)) is not bool:
        raise ValueError("Expected boolean data_quality.session_isolation")
    if requested or options.get("session_isolation") or "training_ops" in spec or "formal_window" in spec:
        spec.setdefault("session_isolation", SESSION_VERSION)
    return enabled(spec)


def scan_view(view, held_out, validation, inventory=None, *, dev_keys=()):
    """Only held-out identities stay in memory. Read the training view in batches."""
    import pyarrow.parquet as pq
    from scripts.text_inventory import COLUMNS, files, verify_view
    from tasks.lccc import classify_lccc_turns

    root = Path(view["directory"])
    base_only = view["identity"].get("base_only", False)
    if validation:
        verify_view(root, view)
    test_keys, validation_keys = set(), set(dev_keys)
    sealed_sources = view.get("sealed_test_sources", ())
    if validation and sealed_sources:
        check_sources(sealed_sources, test_keys, train=False)
    for name, split, path in files(root, base_only=base_only):
        if validation != (split != "train") or split == "test" and sealed_sources:
            continue
        target = (test_keys if split == "test" else validation_keys) if validation else held_out
        guard = SplitGuard("cpt" if name == "base" else "distill", held_out=target,
                           include_documents=True, session_isolation=True)
        with pq.ParquetFile(path) as shard:
            columns = [COLUMNS[name], *(key for key in LINEAGE_COLUMNS if key in shard.schema_arrow.names)]
            if name == "base" and "turns" in shard.schema_arrow.names:
                columns.append("turns")
                dialogue = SplitGuard("distill", held_out=target, session_isolation=True)
            count = 0
            for batch in shard.iter_batches(columns=columns, batch_size=2048):
                for row in batch.to_pylist():
                    count += 1
                    try:
                        if name == "dialogue":
                            decision = classify_lccc_turns(row.pop("turns"))
                            if decision["status"] != "accepted":
                                raise ValueError("Unusable SFT conversation")
                            row["messages"] = decision["messages"]
                        keys = guard.check(row, validation, test=split == "test",
                                           allow_agent_lineage_only=name == "base")
                        if name == "base" and row.get("turns") is not None:
                            decision = classify_lccc_turns(row["turns"])
                            if decision["status"] != "accepted":
                                raise ValueError("Unusable BASE conversation")
                            keys.update(dialogue.check({"messages": decision["messages"]}, validation,
                                                       test=split == "test"))
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"{name}/{split} {path}:{count}: {exc}") from exc
                    if inventory is not None and split != "test":
                        for kind, value in sorted(keys):
                            if kind in ("compact", "compact_prompt"):
                                inventory.write(value.encode("ascii") + b"\n")
            if not count or count != shard.metadata.num_rows:
                raise ValueError(f"Empty or incomplete Parquet shard: {path}")
    if validation:
        require_test_independence(validation_keys, test_keys)
        held_out.update(validation_keys)
        return test_keys
    verify_view(root, view)


@contextmanager
def extended_inventory(root, view):
    """Never edit a staged view. Bind the extra hashes to a fresh cycle file."""
    from eval.fixed_scoring import sha256_file
    from eval.strict import check_inventory
    import shutil

    original = Path(view["directory"]) / "training.sha256"
    target = root / "training.sha256"
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / target.name
        shutil.copyfile(original, staged)
        if sha256_file(staged) != view["inventory_digest"]:
            raise ValueError("Parquet exclusion inventory changed")
        with staged.open("ab") as stream:
            yield stream
        digest = check_inventory(staged)
        if target.is_symlink() or (target.exists() and check_inventory(target) != digest):
            raise ValueError("Session inventory changed on resume")
        if not target.exists():
            staged.rename(target)
