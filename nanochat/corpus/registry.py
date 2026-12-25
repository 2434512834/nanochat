"""Split-aware provenance for training_ops sources. Local files only."""

import csv
import io
from array import array
from pathlib import Path, PurePosixPath
import sys

from data.dataset_reader import detect_format, iter_records
from data.parquet.quality import raw_hash, sha256_bytes, sha256_file
from nanochat.training_ops.quality import _version
from nanochat.training_ops.quality_rules import invalid_value, split_name
from nanochat.training_routes.admission import parse_training_row, required_text


TRAIN_STAGES = frozenset({
    "base", "cpt", "mid", "sft", "specialist_sft", "preference", "dpo", "kd", "rlvr",
    "agent_trajectory", "agent_environment", "agent_sft", "agent_bc", "agent_kd", "agent_dpo",
    "agent_rlvr", "alignment",
})
AUXILIARY = {"index", "calibration", "validation", "test"}
VERSION = "corpus-assets-v1"
DEFAULTS = dict(
    dataset_version="UNKNOWN", source_url=None, license="UNKNOWN", language="UNKNOWN",
    domain="general", quality_level="UNKNOWN", difficulty=None, record_count=None,
    token_count=None, supervised_token_count=None, schema_version="1", parent_dataset=None,
    created_at=None, processing_version=VERSION, reader={}, origin="UNKNOWN", format="auto",
)
ALIASES = {"source_id": "dataset_id", "path": "source_path", "task": "task_family",
           "stage": "training_stage"}


def canonical_split(split):
    return "calibration" if split == "calibration" else split_name(split)


def _inventory(options):
    """Consume the five-column scripts.corpus_inventory CSV without opening remote data."""
    if set(options) - {"path", "root", "sha256", "dataset_version", "prefix"}:
        raise ValueError("Unknown inventory option")
    path = Path(options["path"])
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    if options.get("sha256", digest) != digest:
        raise ValueError("inventory.csv SHA256 mismatch")
    root = options.get("root")
    if root is not None:
        root = Path(required_text(root, "inventory root")).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Expected a local inventory directory")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["类别", "用途", "集合", "记录数", "相对路径"]:
        raise ValueError("Expected a scripts.corpus_inventory CSV header")
    for category, purpose, name, count, relative in reader:
        rel = PurePosixPath(relative)
        if rel.is_absolute() or ".." in rel.parts or "\\" in relative or ":" in relative:
            raise ValueError(f"Unsafe inventory path: {relative}")
        split = canonical_split(name)
        match rel.parts:
            case ("dialogues", "accepted", part, folder) if canonical_split(part) == split:
                language, task = folder.split("_", 1)
                domain, stage, fmt = "dialogue", "sft", "parquet"
            case ("specialists", kind, task, filename) if filename == f"{name}.jsonl":
                domain, language, fmt = task, "UNKNOWN", "jsonl"
                stage = {"formal": "rlvr", "teacher": "kd", "index": "index",
                         "project": "agent_environment", "cold": "specialist_sft",
                         "continual": "specialist_sft", "repair": "specialist_sft"}[kind]
            case _:
                raise ValueError(f"Unexpected inventory path or split: {relative}")
        if not count.isdecimal() or not int(count):
            raise ValueError("Expected a positive inventory row count")
        source = root / rel if root else rel
        if root and not source.resolve(strict=True).is_relative_to(root):
            raise ValueError("Source escapes inventory root")
        if split != "train" and stage != "index":
            stage = {"calibration": "calibration", "test": "test", "sealed_test": "test"}.get(
                split, "validation")
        yield dict(dataset_id=f"{options.get('prefix', 'inventory')}:{rel.as_posix()}",
                   dataset_name=f"{purpose}/{category}", dataset_version=options.get("dataset_version", "UNKNOWN"),
                   source_path=source.as_posix(), split=split, record_count=int(count),
                   domain=domain, task_family=task, language=language, training_stage=stage, format=fmt,
                   inventory_sha256=digest), root is None


def _files(path, fmt):
    if path.is_symlink():
        raise ValueError(f"Symlink source: {path}")
    path = path.resolve(strict=True)
    files = []
    if path.is_file():
        files.append(path)
    elif path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_symlink():
                raise ValueError(f"Symlink in source: {child}")
            if child.is_file():
                files.append(child)
    if not files:
        raise ValueError(f"No local files at {path}")
    for child in files:
        actual = "bin" if child.suffix.lower() == ".bin" else detect_format(child)
        if fmt != "auto" and fmt != actual:
            raise ValueError(f"Unexpected source format at {child}: expected {fmt}")
        before = _version(child)
        digest = sha256_file(child)
        if before != _version(child) or not before[2]:
            raise ValueError(f"Empty or changing file: {child}")
        yield dict(path=child.as_posix(), format=actual, sha256=digest, size=before[2])


class Registry:
    def __init__(self):
        self.datasets = {}
        self._owners = {}
        self._inventories = {}

    @classmethod
    def from_manifest(cls, path):
        """Rebind local files to the exact snapshot in a registration/review manifest."""
        manifest = parse_training_row(Path(path).read_bytes())
        if (manifest.get("version") != VERSION or manifest.get("operation") not in {"register", "review"}
                or invalid_value(manifest) or not manifest.get("datasets")):
            raise ValueError("Expected a corpus asset manifest")
        registry = cls()
        for name in manifest["dataset_order"]:
            row = manifest["datasets"][name]
            registry._add({k: v for k, v in row.items() if k != "files"}, row["source_type"] == "inventory")
        if registry.datasets != manifest["datasets"]:
            raise ValueError("Registration snapshot mismatch")
        return registry

    @classmethod
    def from_config(cls, config):
        if not isinstance(config, dict) or set(config) - {"sources", "views", "inventory"}:
            raise ValueError("Expected corpus sources, inventory and/or views")
        if invalid_value(config):
            raise ValueError("Invalid registry metadata")
        registry = cls()
        inventory = config.get("inventory")
        if inventory is not None:
            for item, deferred in _inventory(inventory):
                registry._inventories[Path(inventory["path"]).resolve()] = item["inventory_sha256"]
                registry._add(item, deferred)
        for source in config.get("sources", []):
            registry._add(source)
        for view in config.get("views", []):
            if not {"parent_dataset", "training_stage", "dataset_id"} <= set(view) or set(view) - {
                    "parent_dataset", "dataset_id", "training_stage", "task_family", "dataset_name"}:
                raise ValueError("Views must bind a parent, dataset_id and stage")
            parent = registry.datasets[view["parent_dataset"]]
            inherited = {k: v for k, v in parent.items() if k not in {"files", "source_type"}}
            registry._add(inherited | view, parent["source_type"] == "inventory")
        if not registry.datasets:
            raise ValueError("No datasets registered")
        return registry

    def _add(self, source, deferred=False):
        source = dict(source)
        declared = source.pop("source_type", None)
        for key, value in ALIASES.items():
            if key in source:
                if value in source and source[key] != source[value]:
                    raise ValueError(f"Ambiguous {key} and {value}")
                source[value] = source.pop(key)
        if set(source) - DEFAULTS.keys() - set(ALIASES.values()) - {
                "dataset_name", "split", "sha256", "inventory_sha256", "long_type", "code_language"}:
            raise ValueError(f"Unsupported source metadata: {sorted(source)}")
        row = DEFAULTS | source
        name = required_text(row["dataset_id"], "dataset_id")
        if name in self.datasets:
            raise ValueError(f"Duplicate dataset_id {name}")
        row.setdefault("dataset_name", name)
        row.setdefault("task_family", row["domain"])
        for field in ("dataset_name", "task_family", "source_path", "training_stage"):
            required_text(row[field], field)
        for key in ("record_count", "token_count", "supervised_token_count"):
            if row[key] is not None and (type(row[key]) is not int or row[key] < 0):
                raise ValueError(f"Expected nonnegative integer or null: {key}")
        if (row["supervised_token_count"] is not None and row["token_count"] is not None
                and row["supervised_token_count"] > row["token_count"]):
            raise ValueError("Supervision exceeds token count")
        if not isinstance(row["reader"], dict) or "format" in row["reader"]:
            raise ValueError("Use the top-level source format and reader options")
        split = row["split"] = canonical_split(row["split"])
        stage = row["training_stage"]
        if stage not in TRAIN_STAGES | AUXILIARY:
            raise ValueError(f"Unknown stage {stage}")
        if stage in AUXILIARY - {"index"} and split == "train":
            raise ValueError("Holdout stage cannot use a training split")
        parent = row["parent_dataset"]
        if parent is not None:
            if parent not in self.datasets or self.datasets[parent]["split"] != split:
                raise ValueError("Parent must be registered earlier in the same split")
        if deferred:
            row.update(files=[], source_type="inventory", sha256=None)
        else:
            path = Path(row["source_path"]).expanduser()
            files = list(_files(path, row["format"]))
            path = path.resolve(strict=True)
            digest = (raw_hash([(Path(f["path"]).relative_to(path).as_posix(), f["sha256"]) for f in files])
                      if path.is_dir() else files[0]["sha256"])
            if row.get("sha256", digest) != digest:
                raise ValueError(f"Dataset SHA256 mismatch for {name}")
            for f in files:
                if self._owners.setdefault(f["sha256"], split) != split:
                    raise ValueError(f"Identical file bytes in different splits: {name}")
            row.update(source_path=path.as_posix(), source_type="directory" if path.is_dir() else "file",
                       files=files, sha256=digest)
            if any(f["format"] == "bin" for f in files):
                if not all(f["format"] == "bin" for f in files):
                    raise ValueError("Do not combine binary and text sources")
                width = {"uint16": 2, "uint32": 4, "int32": 4}.get(row["reader"].get("dtype"))
                if not width or any(f["size"] % width for f in files):
                    raise ValueError("Raw binary tokens require a dtype and aligned file lengths")
                count = sum(f["size"] // width for f in files)
                if row["token_count"] not in (None, count):
                    raise ValueError("Binary token count mismatch")
                row["token_count"] = count
        if declared is not None and declared != row["source_type"]:
            raise ValueError(f"Wrong source_type for {name}")
        self.datasets[name] = row

    def check_snapshot(self):
        for path, digest in self._inventories.items():
            if sha256_file(path) != digest:
                raise ValueError("Inventory changed after registration")
        for row in self.datasets.values():
            if row["files"] and list(_files(Path(row["source_path"]), row["format"])) != row["files"]:
                raise ValueError(f"Source changed after registration: {row['dataset_id']}")

    def sources(self, dataset_id):
        """Adapt a registered view to one existing training_ops source per file."""
        row = self.datasets[dataset_id]
        if not row["files"]:
            raise ValueError(f"Bind a local inventory root before consuming {dataset_id}")
        metadata = {key: val for key, val in row.items() if key != "files"}
        for f in row["files"]:
            yield {**metadata, **f, "source_id": dataset_id, "task": row["task_family"],
                   "stage": row["training_stage"], "reader": {**row["reader"], "format": f["format"]}}

    def training_sources(self, stage):
        if stage not in TRAIN_STAGES:
            raise ValueError(f"Unsupported training stage: {stage}")
        for name, row in self.datasets.items():
            if row["training_stage"] == stage and row["split"] == "train":
                yield from self.sources(name)

    def token_blocks(self, dataset_id, *, block_tokens=65536):
        """Yield CPU arrays for explicitly typed, headerless local token shards."""
        if type(block_tokens) is not int or block_tokens < 1:
            raise ValueError("Expected a positive block size")
        for source in self.sources(dataset_id):
            if source["format"] != "bin":
                raise ValueError("Expected binary tokens")
            reader = source["reader"]
            order = reader.get("byteorder", "little")
            if order not in ("little", "big"):
                raise ValueError("Unsupported byte order")
            code = {"uint16": "H", "uint32": "I", "int32": "i"}[reader["dtype"]]
            with Path(source["path"]).open("rb") as stream:
                width = array(code).itemsize
                if width != (2 if code == "H" else 4):
                    raise ValueError("Unsupported native token width")
                while raw := stream.read(width * block_tokens):
                    block = array(code)
                    block.frombytes(raw)
                    if order != sys.byteorder:
                        block.byteswap()
                    if min(block) < 0 or ("vocab_size" in reader and max(block) >= reader["vocab_size"]):
                        raise ValueError("Token out of vocabulary")
                    yield source, block

    def records(self, dataset_id, *, reader_options=None):
        row = self.datasets[dataset_id]
        total = 0
        for source in self.sources(dataset_id):
            if source["format"] == "bin":
                raise ValueError("Register token binaries separately. Text review requires the original records")
            opts = source["reader"] | (reader_options or {})
            if opts["format"] == "txt":
                opts.setdefault("text_mode", "file" if source["stage"] in {"base", "cpt"} else "line")
            for record in iter_records(source["path"], opts):
                total += 1
                if record.fatal or invalid_value(record.raw) or (record.error and record.raw is None):
                    raise ValueError(f"{source['path']}:{record.position}: {record.error or 'invalid value'}")
                if isinstance(record.raw, dict) and "split" in record.raw:
                    if canonical_split(record.raw["split"]) != row["split"]:
                        raise ValueError(f"Record split mismatch at {source['path']}:{record.position}")
                yield source, record
        if not total or row["record_count"] not in (None, total):
            raise ValueError(f"Record count mismatch for {dataset_id}: {total}")
