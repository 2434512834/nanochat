"""Exact finite-epoch admission budgets with reusable, disk-backed tokenization.

Only one local partition is prepared per rank. Rendering happens once, before
the LR horizon is chosen; the training packer then reads those exact results.
"""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from filelock import FileLock
from nanochat.reasoning.protocol import REGION_SCHEMA_VERSION
from nanochat.supervised_loss import valid_region_ids


def reject_rendered_overlap(train, validation, rank=0, world_size=1, test=None):
    """Index held-out token sequences, then stream this rank's training rows."""
    def signatures(packer, start, stride):
        for index in range(start, len(packer.dataset), stride):
            record, _ = packer.prepare_example(index)
            if record is not None:
                payload = json.dumps(record[0], separators=(",", ":")).encode()
                yield index, hashlib.sha256(payload).digest()

    held_out = {digest: ("val", i) for i, digest in signatures(validation, 0, 1)}
    if test is not None:
        for index, digest in signatures(test, 0, 1):
            split, other = held_out.setdefault(digest, ("test", index))
            if split == "val":
                raise ValueError(f"rendered SFT overlap: test[{index}] and val[{other}]")
    for index, digest in signatures(train, rank, world_size):
        if digest in held_out:
            split, other = held_out[digest]
            raise ValueError(f"rendered SFT overlap: train[{index}] and {split}[{other}]")


def verify_lccc_rendered_overlap(train, validation, test, root, binding):
    """Reuse a completed audit of the same byte-verified data and renderer."""
    from importlib.metadata import version
    import sys

    from nanochat.run_identity import _write_json_atomic, source_fingerprint

    repo = Path(__file__).resolve().parents[1]
    identity = {
        **binding,
        "version": 1,
        "source": source_fingerprint(repo)["sha256"],
        "data_helpers": {name: _sha256_file(repo / "data" / name)
                         for name in ("session_identity.py", "text_signals.py")},
        "python": list(sys.version_info[:3]),
        "dependencies": {name: version(name) for name in ("pyarrow", "rustbpe", "tiktoken")},
        "splits": [packer.data_binding for packer in (train, validation, test) if packer is not None],
    }
    payload = _json(identity)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    path = Path(root) / "sft_rendered_split_audits" / f"{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        try:
            cached = json.loads(path.read_bytes())
        except (FileNotFoundError, ValueError):
            cached = None
        if cached == identity:
            return True
        reject_rendered_overlap(train, validation, test=test)
        _write_json_atomic(path, identity)
    return False


ADMISSION_VERSION = 2
ADMITTED_LR_POLICY = "admitted-examples-v1"
STEP_LR_POLICY = "optimizer-steps-v1"


def validate_lr_progress_policy(policy, iterations):
    if policy not in (STEP_LR_POLICY, ADMITTED_LR_POLICY):
        raise ValueError("Unsupported SFT learning-rate progress policy")
    if (type(iterations) is not int or iterations == 0 or iterations < -1
            or (policy == STEP_LR_POLICY) != (iterations > 0)):
        raise ValueError("SFT learning-rate progress policy differs from its training horizon")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _reject_sidecars(path):
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise ValueError("SFT admission cache has an unexpected SQLite sidecar")


class PreparedExamples:
    """Read-only indexed admission results; no corpus-sized Python token list."""

    def __init__(self, directory, identity, *, reused):
        self.directory = directory
        self.reused = reused
        self.connection = None
        manifest_path = directory / "manifest.json"
        self.path = directory / "examples.sqlite"
        if directory.is_symlink() or manifest_path.is_symlink() or self.path.is_symlink():
            raise ValueError("SFT admission cache symbolic links are not allowed")
        _reject_sidecars(self.path)
        before = _file_identity(self.path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("identity") != identity or manifest.get("file_sha256") != _sha256_file(self.path):
            raise ValueError("SFT admission cache identity or bytes differ")
        if _file_identity(self.path) != before:
            raise ValueError("SFT admission cache changed while verifying")
        self.identity = before
        self.plan = manifest["plan"]
        expected_rows = len(range(identity["rank"], identity["dataset_size"], identity["world_size"]))
        if (self.plan.get("version") != ADMISSION_VERSION
                or self.plan.get("examples") != expected_rows
                or type(self.plan.get("accepted_examples")) is not int
                or not 0 <= self.plan["accepted_examples"] <= expected_rows
                or self.plan.get("rejected_examples") != expected_rows - self.plan["accepted_examples"]):
            raise ValueError("SFT admission cache has invalid counts")
        self.fingerprint = hashlib.sha256(_json({"identity": identity, "plan": self.plan}).encode("utf-8")).hexdigest()
        # A plain read-only connection can still observe a writer's WAL even
        # though the verified main DB inode, timestamps and bytes do not move.
        self.connection = sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            self.connection.execute("PRAGMA query_only=ON")
            row = self.connection.execute("SELECT payload FROM plan").fetchone()
            if row is None or json.loads(row[0]) != self.plan:
                raise ValueError("SFT admission cache plan differs from its rendered bytes")
            # Recompute the logical identity from the real rows. Neither a
            # manifest nor the SQL summary alone proves that token IDs/masks
            # are the ones bound to an exact-resume checkpoint.
            content = hashlib.sha256()
            accepted = examples = 0
            reasons = Counter()
            for index, payload in self.connection.execute("SELECT logical_id, payload FROM examples ORDER BY logical_id"):
                if index != identity["rank"] + examples * identity["world_size"]:
                    raise ValueError("SFT admission cache logical indices differ")
                record = json.loads(payload)
                self._validate_record(record, identity)
                rendered, reason = record
                data = _json(record).encode("utf-8")
                content.update(index.to_bytes(8, "big"))
                content.update(len(data).to_bytes(8, "big"))
                content.update(data)
                examples += 1
                accepted += rendered is not None
                if reason is not None:
                    reasons[reason] += 1
            actual = {
                "version": ADMISSION_VERSION, "examples": examples,
                "accepted_examples": accepted, "rejected_examples": examples - accepted,
                "rejected_reasons": dict(reasons), "content_sha256": content.hexdigest(),
            }
            if actual != self.plan or _file_identity(self.path) != before:
                raise ValueError("SFT admission cache content differs from its plan")
            _reject_sidecars(self.path)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _validate_record(record, identity):
        if not isinstance(record, list) or len(record) != 2:
            raise ValueError("Invalid SFT admission cache record")
        rendered, reason = record
        if rendered is None:
            if not isinstance(reason, str) or not reason:
                raise ValueError("Invalid SFT admission rejection")
            return
        if not isinstance(rendered, list) or len(rendered) != 4 or reason is not None:
            raise ValueError("Invalid rendered SFT admission")
        ids, mask, regions, cropped = rendered
        if (not isinstance(ids, list) or not isinstance(mask, list)
                or not 2 <= len(ids) == len(mask) <= identity["row_capacity"]
                or any(type(token) is not int or token < 0 or
                       (identity["vocab_size"] is not None and token >= identity["vocab_size"]) for token in ids)
                or any(type(value) not in (int, bool) or value not in (0, 1) for value in mask)
                or mask[0] or not any(mask[1:]) or not valid_region_ids(mask, regions)
                or type(cropped) is not int or cropped < 0):
            raise ValueError("Invalid SFT admission tokens or supervision")

    def worker_reader(self):
        """Open a thread-local read-only handle on the previously verified file."""
        from copy import copy
        _reject_sidecars(self.path)
        if _file_identity(self.path) != self.identity:
            raise ValueError("SFT admission cache changed before prefetch")
        reader = copy(self)
        reader.connection = sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)
        return reader

    def get(self, index):
        _reject_sidecars(self.path)
        if _file_identity(self.path) != self.identity:
            raise ValueError("SFT admission cache changed during training")
        row = self.connection.execute("SELECT payload FROM examples WHERE logical_id=?", (index,)).fetchone()
        _reject_sidecars(self.path)
        if _file_identity(self.path) != self.identity:
            raise ValueError("SFT admission cache changed during training")
        if row is None:
            raise ValueError(f"SFT admission cache is missing logical example {index}")
        rendered, reason = json.loads(row[0])
        return rendered, reason

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def prepare_examples(packer, cache_root, binding):
    """Atomically publish a deterministic admission plan and its rendered rows."""
    # Repeating epochs reshuffle membership across ranks, so their admission
    # store is a shared full-corpus plan. A finite epoch has frozen partitions.
    rank, world_size = (0, 1) if packer.repeat else (packer.rank, packer.world_size)
    identity = {
        "version": ADMISSION_VERSION, "region_schema_version": REGION_SCHEMA_VERSION, "binding": binding,
        "dataset_size": len(packer.dataset), "rank": rank,
        "world_size": world_size, "row_capacity": packer.row_capacity,
        "vocab_size": packer.vocab_size,
    }
    key = hashlib.sha256(_json(identity).encode("utf-8")).hexdigest()
    root = Path(cache_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / key
    with FileLock(str(root / f".{key}.lock")):
        if directory.exists() or directory.is_symlink():
            return PreparedExamples(directory, identity, reused=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=root))
        try:
            path = stage / "examples.sqlite"
            content = hashlib.sha256()
            accepted = examples = 0
            reasons = Counter()
            connection = sqlite3.connect(path)
            try:
                connection.execute("CREATE TABLE examples(logical_id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
                with connection:
                    for index in range(rank, len(packer.dataset), world_size):
                        rendered, reason = packer.prepare_example(index)
                        # Reject malformed render output before publishing any
                        # directory, rather than leaving an unusable cache.
                        PreparedExamples._validate_record([list(rendered) if rendered is not None else None, reason], identity)
                        payload = _json([rendered, reason])
                        content.update(index.to_bytes(8, "big"))
                        data = payload.encode("utf-8")
                        content.update(len(data).to_bytes(8, "big"))
                        content.update(data)
                        connection.execute("INSERT INTO examples VALUES (?, ?)", (index, payload))
                        examples += 1
                        accepted += rendered is not None
                        if reason is not None:
                            reasons[reason] += 1
                    plan = {
                        "version": ADMISSION_VERSION, "examples": examples,
                        "accepted_examples": accepted, "rejected_examples": examples - accepted,
                        "rejected_reasons": dict(reasons), "content_sha256": content.hexdigest(),
                    }
                    connection.execute("CREATE TABLE plan(payload TEXT NOT NULL)")
                    connection.execute("INSERT INTO plan VALUES (?)", (_json(plan),))
            finally:
                connection.close()
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            manifest = {
                "identity": identity,
                "file_sha256": _sha256_file(path),
                "plan": plan,
            }
            with (stage / "manifest.json").open("w", encoding="utf-8") as stream:
                stream.write(_json(manifest) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(stage, directory)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return PreparedExamples(directory, identity, reused=False)


def combine_admission_plans(stores, dataset_size):
    """Freeze one budget and the ordered rank identities for exact resume."""
    if sum(item["plan"]["examples"] for item in stores) != dataset_size:
        raise ValueError("SFT admission partitions do not cover the dataset")
    accepted = sum(item["plan"]["accepted_examples"] for item in stores)
    if accepted < 1:
        raise ValueError("SFT finite epoch has no usable training examples")
    return {
        "version": ADMISSION_VERSION, "dataset_examples": dataset_size,
        "accepted_examples": accepted,
        "rank_fingerprints": [item["fingerprint"] for item in stores],
    }
