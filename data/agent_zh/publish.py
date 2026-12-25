"""Reproducible publication, source isolation and cross-view integrity."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.zh_skills.publish import encode
from nanochat.training_routes.admission import parse_training_row, reward_question_key
from .generation import FIELDS, SPLITS, groups, parameters
from .views import views

FORMAT = "agent-zh-v2"
PATHS = tuple(f"{kind}/{split}.jsonl" for kind in ("agent", "sft", "kd", "dpo")
              for split in SPLITS if kind == "agent" or split != "test")


class SplitAudit:
    """Keep IDs and sources isolated. Reserve feature domains only for their named OOD slice."""
    def __init__(self):
        self.owner = defaultdict(dict)
        self.reserved = defaultdict(set)
        self.development = defaultdict(set)
        self.samples = set()

    def add(self, row):
        split, meta = row["split"], row["agent_metadata"]
        if split not in SPLITS or split != meta["split"] or any(row[k] != meta[k] for k in FIELDS):
            raise ValueError("Inconsistent Agent provenance")
        if row["sample_id"] in self.samples:
            raise ValueError("Duplicate Agent sample")
        self.samples.add(row["sample_id"])
        for key in (*FIELDS, "environment_seed", "counterfactual_group", "entity", "question_sha256"):
            if meta[key] is not None:
                self._bind("sample_id" if key == "parent_id" else key, meta[key], split)
        for doc in meta["source_document"]:
            self._bind("source_document", doc, split)
        self._bind("prompt", reward_question_key(row["prompt"]), split)
        aliases = row["environment"].get("aliases", {})
        combo = tuple(sorted(aliases.get(t, t) for t in row["environment"]["tools"]))
        features = {
            "OOD_TEMPLATE": [meta["template_family"]],
            "OOD_TOOL": list(aliases),
            "OOD_COMPOSITION": [combo],
            "OOD_ARGUMENT": [tuple(sorted(row["environment"].get("argument_aliases", {}).get("query_table", {})))],
            "OOD_ENVIRONMENT": [(bool(row["environment"].get("permission_changes")),
                                 bool(row["environment"].get("timeout_after_submit")))],
        }
        for label, keys in features.items():
            if split != "test":
                self.development[label].update(keys)
            elif meta["evaluation_slice"] == label:
                if not keys:
                    raise ValueError(f"Missing {label} provenance")
                self.reserved[label].update(keys)
            if self.reserved[label] & self.development[label]:
                raise ValueError(f"Agent leakage in {label}")

    def _bind(self, key, value, split):
        if self.owner[key].setdefault(value, split) != split:
            raise ValueError(f"Agent leakage in {key}")


@contextmanager
def output_folder(output):
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"), TemporaryDirectory(dir=target.parent) as temp:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage = Path(temp) / "dataset"
        stage.mkdir()
        yield stage
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage.rename(target)


def _write_or_compare(config, folder, *, compare):
    counts, audit = Counter(), SplitAudit()
    stats = {s: defaultdict(Counter) for s in SPLITS}
    digests = {name: sha256() for name in PATHS}
    with ExitStack() as stack:
        streams = {}
        for name in PATHS:
            path = folder / name
            if not compare:
                path.parent.mkdir(exist_ok=True)
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError(f"Unexpected symlink for {name}")
            streams[name] = stack.enter_context(path.open("rb" if compare else "xb"))
        for rows in groups(config):
            for row in rows:
                audit.add(row)
                meta = row["agent_metadata"]
                for key in ("kind", "difficulty", "task_family", "evaluation_slice", "intervention"):
                    if meta[key] is not None:
                        stats[row["split"]][key][str(meta[key])] += 1
            for name, item in views(rows):
                if name.startswith("dpo/"):
                    stats[item["split"]]["preference_type"][item["agent_metadata"]["preference_type"]] += 1
                raw = encode(item)
                digests[name].update(raw)
                counts[name] += 1
                if compare:
                    if streams[name].readline(len(raw) + 1) != raw:
                        raise ValueError(f"Replay mismatch in {name} line {counts[name]}")
                else:
                    streams[name].write(raw)
        if set(counts) != set(PATHS):
            raise ValueError("Missing Agent view")
        if compare and any(stream.read(1) for stream in streams.values()):
            raise ValueError("Unexpected trailing data")
    files = {name: d.hexdigest() for name, d in digests.items()}
    files["statistics.json"] = sha256(encode(stats)).hexdigest()
    manifest = dict(format=FORMAT, config=config, counts=counts, files=files)
    all_files = {**files, "manifest.json": sha256(encode(manifest)).hexdigest()}
    checksums = "".join(f"{value}  {name}\n" for name, value in sorted(all_files.items())).encode()
    for name, raw in (("manifest.json", encode(manifest)), ("statistics.json", encode(stats)), ("SHA256SUMS", checksums)):
        path = folder / name
        if compare:
            if path.is_symlink() or path.read_bytes() != raw:
                raise ValueError(f"Changed Agent {name}")
        else:
            path.write_bytes(raw)
    return manifest


def publish(config, output):
    options = parameters(config)
    with output_folder(output) as stage:
        return _write_or_compare(options, stage, compare=False)


def check(root):
    root = Path(root)
    path = root / "manifest.json"
    if root.is_symlink() or path.is_symlink():
        raise ValueError("Unexpected Agent manifest link")
    manifest = parse_training_row(path.read_bytes())
    if manifest["format"] != FORMAT:
        raise ValueError("Expected an agent-zh-v2 dataset")
    return _write_or_compare(parameters(manifest["config"]), root, compare=True)
