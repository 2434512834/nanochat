"""Exact finite-epoch admission budgets with reusable, disk-backed tokenization.

Only one local partition is prepared per rank. Rendering happens once, before
the LR horizon is chosen; the training packer then reads those exact results.
"""

from array import array
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unicodedata

from data.session_identity import SESSION_FIELDS
from filelock import FileLock
from nanochat.reasoning.protocol import REGION_SCHEMA_VERSION
from nanochat.supervised_loss import supervised_example_error


def _normalized_messages(messages, *, collapse_whitespace=True):
    """Compare text without erasing role, turn or tool boundaries."""
    def normalize(value):
        value = unicodedata.normalize("NFKC", value)
        return " ".join(value.split()) if collapse_whitespace else value

    result = []
    for message in messages:
        role, content = message["role"], message["content"]
        if isinstance(content, list):
            content = [[part["type"], normalize(part["text"])] for part in content]
        else:
            content = normalize(content)
        result.append([role, content])
    return result


def _overlap_signatures(row, record, source):
    from data.document_identity import document_ids

    ids, mask, _, _ = record
    signatures = {"rendered": ids}
    diagnostics = {"supervised_targets": [token for token, target in zip(ids, mask) if target]}
    if isinstance(row, dict) and row.get("messages"):
        messages = _normalized_messages(row["messages"])
        signatures["conversation"] = messages
        signatures["raw_conversation"] = row["messages"]
        signatures["unicode_conversation"] = _normalized_messages(row["messages"], collapse_whitespace=False)
        prompt = [message for message in messages if message[0] != "assistant"]
        if prompt:
            signatures["prompt"] = prompt
        for key in (*SESSION_FIELDS, "group_id", "family_id", "semantic_cluster", "parent_id", "sample_id"):
            if key == "sample_id" and source.get("sample_id_is_ordinal"):
                continue
            if row.get(key) is not None:
                signatures[key] = [row.get("source_id"), row[key]]
        if row.get("source_file") is not None and row.get("source_position") is not None:
            signatures["source_location"] = [row["source_file"], row["source_position"]]
    if "source_identity" in source:
        signatures["source_identity"] = source["source_identity"]
    identities = list(signatures.items())
    if isinstance(row, dict) and row.get("messages"):
        # A single supervised user turn can leak even when the rest of the conversation differs.
        identities.extend(("prompt_turn", text) for text in dict.fromkeys(
            _json(content) for role, content in messages if role == "user"
        ))
        identities.extend(("document", value) for value in dict.fromkeys(document_ids(row)))
    return identities, diagnostics


def reject_rendered_overlap(train, validation, rank=0, world_size=1, test=None, *, exclude_train=False):
    """Index held-out signatures and stream training inputs, including truncated targets."""
    held_out = {}
    excluded = []
    report = {}
    for split, packer in (("val", validation), ("test", test), ("train", train)):
        if packer is None:
            continue
        counts = Counter(dict.fromkeys(("raw_examples", "effective_examples", "invalid_examples", "duplicates",
                                        "truncated_examples", "input_tokens", "supervised_targets"), 0))
        reasons, tasks, task_targets, sources = Counter(), Counter(), Counter(), Counter()
        start, stride = (rank, world_size) if split == "train" else (0, 1)
        for index in range(start, len(packer.dataset), stride):
            counts["raw_examples"] += 1
            record, reason = packer.prepare_example(index)
            if record is None:
                reasons[reason] += 1
                counts["invalid_examples"] += 1
                continue
            row = packer.dataset[index]
            source = packer.source_info(index)
            signatures, diagnostics = _overlap_signatures(row, record, source)
            duplicate = False
            for key, payload in [*signatures, *diagnostics.items()]:
                signature = (key, hashlib.sha256(_json(payload).encode()).digest())
                peer = held_out.get(signature)
                if peer is not None and peer[0] != split:
                    counts[f"overlap_{key}"] += 1
                    if key not in diagnostics:
                        if split != "train" or not exclude_train:
                            raise ValueError(f"rendered SFT overlap ({key}): {split}[{index}] "
                                             f"and {peer[0]}[{peer[1]}]")
                        duplicate = True
                if split != "train" and peer is None:
                    held_out[signature] = (split, index)
            if duplicate:
                excluded.append(index)
                counts["duplicates"] += 1
                reasons["heldout_overlap"] += 1
                continue
            ids, mask, _, cropped = record
            targets = sum(mask)
            task = source.get("task", type(packer.dataset).__name__)
            counts["effective_examples"] += 1
            counts["input_tokens"] += len(ids) - 1
            counts["supervised_targets"] += targets
            counts["truncated_examples"] += bool(cropped)
            tasks[task] += 1
            task_targets[task] += targets
            sources[row.get("source_id", task) if isinstance(row, dict) else task] += 1
        report[split] = {"counts": dict(counts), "rejection_reasons": dict(reasons),
                         "task_examples": dict(tasks), "task_targets": dict(task_targets),
                         "task_shares": {task: count / counts["effective_examples"] for task, count in tasks.items()},
                         "source_shares": {source: count / counts["effective_examples"]
                                           for source, count in sources.items()},
                         "coverage": counts["effective_examples"] / max(1, counts["raw_examples"])}
    return {"splits": report, "excluded_train": excluded}


def audit_sft_splits(train, validation, test, root, binding, *, exclude_train=False):
    """Reuse a completed audit of the same byte-verified data and renderer."""
    from importlib.metadata import version
    import sys

    from nanochat.run_identity import _write_json_atomic, source_fingerprint

    repo = Path(__file__).resolve().parents[1]
    identity = {
        **binding,
        "version": 4,
        "exclude_train": exclude_train,
        "source": source_fingerprint(repo)["sha256"],
        "data_helpers": {name: _sha256_file(repo / "data" / name)
                         for name in ("document_identity.py", "session_identity.py", "text_signals.py")},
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
        if (isinstance(cached, dict) and cached.get("identity") == identity
                and isinstance(cached.get("report"), dict)):
            report = cached["report"]
            if cached.get("report_sha256") == hashlib.sha256(_json(report).encode()).hexdigest():
                return report, True
        report = reject_rendered_overlap(train, validation, test=test, exclude_train=exclude_train)
        _write_json_atomic(path, {"identity": identity, "report": report,
                                  "report_sha256": hashlib.sha256(_json(report).encode()).hexdigest()})
    return report, False


def verify_lccc_rendered_overlap(train, validation, test, root, binding):
    _, reused = audit_sft_splits(train, validation, test, root, binding)
    return reused


def _stage_training_dialogues(path):
    from nanochat.training_routes.admission import (
        distill_messages, parse_training_row, preference_prompt, preference_trajectories, rlvr_messages,
    )

    def dialogue(messages):
        texts = []
        prefixes = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = "\n".join(part["text"] for part in content)
            texts.append(content)
            if message["role"] == "assistant":
                prefixes.append("\n".join(texts))
        full = "\n".join(texts)
        return (full,), tuple(prefix for prefix in prefixes if prefix != full)

    with Path(path).open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = parse_training_row(line)
            if "text" in row:
                yield (row["text"],), ()
            elif "chosen" in row:
                prompt = preference_prompt(row["prompt"])
                answers = (preference_trajectories(row) if isinstance(row["chosen"], list) else
                           ([{"role": "assistant", "content": row[key]}] for key in ("chosen", "rejected")))
                for answer in answers:
                    yield dialogue([*prompt, *answer])
            elif "teacher" in row or "messages" in row:
                yield dialogue(distill_messages(row))
            else:
                yield dialogue(rlvr_messages(row))


def audit_sft_parent_source(metadata, dataset_root, heldout):
    """Verify declared ancestor checkpoints and include their actual training inputs."""
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint
    from nanochat.checkpoint_selection import _run_manifest

    base_identity = None
    stage_shards = []
    ancestors = set()
    unavailable = False
    directory = metadata.get("checkpoint_dir")
    while metadata:
        checkpoint_id = metadata.get("checkpoint_id")
        if checkpoint_id in ancestors:
            raise ValueError("Cycle in SFT initialization checkpoint ancestry")
        if checkpoint_id:
            ancestors.add(checkpoint_id)
        if metadata.get("training_data_identity"):
            base_identity = metadata["training_data_identity"]
        if stage := metadata.get("stage_training"):
            # The scheduled weights are not a corpus. Neither validation view is used for training.
            stage_shards.extend(item for name, item in stage.get("inputs", {}).items()
                                if name not in {"validation", "replay_validation", "schedule"})
            continual = stage.get("settings", {}).get("continual_contract", {})
            stage_shards.extend(domain["train"] for domain in continual.get("files", {}).values()
                                if "train" in domain)
            source = stage.get("source")
        elif provenance := metadata.get("provenance"):
            config = provenance.get("config", {})
            hashes = provenance.get("data_sha256", {})
            for key in ("train", "replay"):
                if path := config.get(key):
                    if path not in hashes:
                        raise ValueError(f"Missing SFT ancestor training data hash: {path}")
                    stage_shards.append({"path": path, "sha256": hashes[path]})
            source = dict(provenance.get("source_checkpoint", {}),
                          checkpoint_dir=config.get("source"), step=config.get("source_step"),
                          checkpoint_id=provenance.get("source_checkpoint_id"))
            if not any(value is not None for value in source.values()):
                source = None
        elif metadata.get("sft_resume"):
            # Older SFT checkpoints only bind an aggregate data hash, not a
            # per-shard inventory. Their checkpoint parent is still auditable.
            unavailable = True
            source = None
            if directory and metadata.get("run_identity"):
                manifest = _run_manifest(Path(directory), "sft", metadata)
                source = manifest["source_checkpoint"]
                if source["checkpoint_id"] != metadata.get("source_checkpoint_id"):
                    raise ValueError("SFT ancestor run record differs from its checkpoint")
        else:
            source = None
        if source is None:
            break
        path, step, expected = (source.get(key) for key in ("checkpoint_dir", "step", "checkpoint_id"))
        if not isinstance(path, str) or not path or type(step) is not int or step < 0 or not expected:
            raise ValueError("Incomplete SFT initialization checkpoint ancestry")
        if expected in ancestors:
            raise ValueError("Cycle in SFT initialization checkpoint ancestry")
        directory = Path(path).resolve()
        try:
            metadata = _verify_candidate_checkpoint(directory, step, purpose="model")
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"Cannot verify SFT ancestor checkpoint: {directory} at step {step}") from error
        if metadata.get("checkpoint_id") != expected:
            raise ValueError(f"SFT ancestor checkpoint ID differs at {directory} step {step}")

    audit = audit_shared_base_source(base_identity, dataset_root, heldout, stage_shards=stage_shards)
    if unavailable and audit["status"] == "passed":
        audit["status"] = "ancestor_source_unavailable"
    return audit


def audit_shared_base_source(base_identity, dataset_root, heldout, *, stage_shards=()):
    """Compare held-out conversations against the checkpoint's actual Train inputs."""
    from nanochat.dataset_isolation import _continual_documents, checked_sha256, document_fingerprints
    import pyarrow.parquet as pq

    base_identity = base_identity if isinstance(base_identity, dict) else {}
    base_shards = [row for row in base_identity.get("shards", ()) if row["split"] == "train"]
    base_paths = {str(Path(row["path"]).resolve()) for row in base_shards}
    train = {}
    for row in (*base_shards, *stage_shards):
        path = str(Path(row["path"]).resolve())
        expected = row["sha256"]
        if path in train and train[path] != expected:
            raise ValueError(f"Conflicting checkpoint-bound training data hashes: {path}")
        train[path] = expected
    stage_paths = train.keys() - base_paths
    if not train:
        return {"status": "base_source_unavailable"}
    train_digests = set(train.values())
    versions = {}

    def check_file(path):
        try:
            return checked_sha256(path)
        except OSError as error:
            raise ValueError(f"SFT dataset {dataset_root} cannot verify checkpoint-bound data: {path}") from error

    heldout = {str(Path(path).resolve()): split for split, paths in heldout.items() for path in paths}
    for path in heldout:
        versions[path] = check_file(path)
        if versions[path][0] in train_digests:
            raise ValueError(f"SFT held-out shard was in Base Train: {path}")
    for path, expected in train.items():
        versions[path] = check_file(path)
        if versions[path][0] != expected:
            raise ValueError(f"Base Train data differs from the parent checkpoint: {path}")

    def documents(path):
        if path not in heldout and path in stage_paths:
            yield from _stage_training_dialogues(path)
            return
        if (path not in heldout and base_identity.get("document_view") == "parquet-and-continual-v1"
                and Path(path).suffix.lower() != ".parquet"):
            for record in _continual_documents(path):
                yield (record.text,), ()
            return
        with pq.ParquetFile(path) as parquet:
            names = parquet.schema_arrow.names
            columns = [name for name in ("text", "turns") if name in names]
            if not columns or any(names.count(name) != 1 for name in columns):
                raise ValueError(f"Expected unambiguous Parquet conversation columns: {path}")
            for batch in parquet.iter_batches(columns=columns, batch_size=1024):
                for row in batch.to_pylist():
                    turns = row.get("turns")
                    full = (row.get("text"),)
                    if isinstance(turns, list) and all(isinstance(turn, str) for turn in turns):
                        complete = len(turns) // 2 * 2
                        full = (*full, "\n".join(turns[:complete]))
                        prefixes = tuple("\n".join(turns[:end]) for end in range(2, complete, 2))
                    else:
                        prefixes = ()
                    yield full, prefixes

    def canonical(texts):
        for text in dict.fromkeys(texts):
            if fingerprints := document_fingerprints(text):
                yield fingerprints[-1]

    full_heldout, prefix_heldout = {}, {}
    for path, split in heldout.items():
        for row, (full, prefixes) in enumerate(documents(path)):
            for index, texts in ((full_heldout, full), (prefix_heldout, prefixes)):
                for fingerprint in canonical(texts):
                    index.setdefault(fingerprint, (path, row, split))

    train_rows = Counter()
    for path in train:
        for row, (full, prefixes) in enumerate(documents(path)):
            train_rows[path in stage_paths] += 1
            # A complete held-out conversation may appear in a longer Train
            # dialogue, but a common opening alone does not identify two dialogues.
            for fingerprint in canonical(full):
                match = full_heldout.get(fingerprint) or prefix_heldout.get(fingerprint)
                if match:
                    break
            else:
                match = next((full_heldout[key] for key in canonical(prefixes) if key in full_heldout), None)
            if match:
                other_path, other_row, split = match
                source = "ancestor stage Train" if path in stage_paths else "Base Train"
                raise ValueError(f"SFT held-out text matches {source}: {path} row {row} "
                                 f"and {other_path} row {other_row} ({split})")
    for path, identity in versions.items():
        if check_file(path) != identity:
            raise ValueError(f"Checkpoint-bound data changed during SFT admission: {path}")
    audit = {"status": "passed" if base_paths else "base_source_unavailable",
             "base_train_shards": len(base_paths), "base_train_documents": train_rows[False],
             "sft_heldout_shards": len(heldout)}
    if stage_paths:
        audit.update(stage_train_shards=len(stage_paths), stage_train_documents=train_rows[True])
    return audit


ADMISSION_VERSION = 2
ADMITTED_DATA_POLICY = "admitted-examples-v2"
STEP_DATA_POLICY = "optimizer-steps-v2"


def validate_data_budget_policy(policy, iterations):
    if policy not in (STEP_DATA_POLICY, ADMITTED_DATA_POLICY):
        raise ValueError("Unsupported SFT data budget policy")
    if (type(iterations) is not int or iterations == 0 or iterations < -1
            or (policy == STEP_DATA_POLICY) != (iterations > 0)):
        raise ValueError("SFT data budget policy differs from its training horizon")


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

    def __init__(self, directory, identity, *, reused, bos_token=None, assistant_end=None):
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
            lengths = array("Q")
            for index, payload in self.connection.execute("SELECT logical_id, payload FROM examples ORDER BY logical_id"):
                if index != identity["rank"] + examples * identity["world_size"]:
                    raise ValueError("SFT admission cache logical indices differ")
                record = json.loads(payload)
                self._validate_record(record, identity, bos_token=bos_token, assistant_end=assistant_end)
                rendered, reason = record
                data = _json(record).encode("utf-8")
                content.update(index.to_bytes(8, "big"))
                content.update(len(data).to_bytes(8, "big"))
                content.update(data)
                examples += 1
                if rendered is not None:
                    accepted += 1
                    lengths.append(len(rendered[0]))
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
            self._lengths = lengths
        except Exception:
            self.close()
            raise

    @staticmethod
    def _validate_record(record, identity, *, bos_token=None, assistant_end=None):
        if not isinstance(record, list) or len(record) != 2:
            raise ValueError("Invalid SFT admission cache record")
        rendered, reason = record
        if rendered is None:
            if not isinstance(reason, str) or not reason:
                raise ValueError("Invalid SFT admission rejection")
            return
        if not isinstance(rendered, list) or len(rendered) != 4 or reason is not None:
            raise ValueError("Invalid rendered SFT admission")
        if supervised_example_error(*rendered, capacity=identity["row_capacity"], vocab_size=identity["vocab_size"],
                                    bos_token=bos_token, assistant_end=assistant_end):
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

    def packing_lengths(self):
        """Iterate only admitted lengths in the verified shard order."""
        _reject_sidecars(self.path)
        if _file_identity(self.path) != self.identity:
            raise ValueError("SFT admission cache changed before counting packed batches")
        return iter(self._lengths)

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
    boundaries = {
        "bos_token": getattr(packer, "bos_token", None) if packer.vocab_size is not None else None,
        "assistant_end": getattr(packer, "assistant_end", None),
    }
    with FileLock(str(root / f".{key}.lock")):
        if directory.exists() or directory.is_symlink():
            return PreparedExamples(directory, identity, reused=True, **boundaries)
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
                        PreparedExamples._validate_record(
                            [list(rendered) if rendered is not None else None, reason], identity, **boundaries)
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
        return PreparedExamples(directory, identity, reused=False, **boundaries)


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
