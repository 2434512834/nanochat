"""Register local sources, review train/holdout conflicts or import BASE documents."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from fractions import Fraction
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory, TemporaryFile

from filelock import FileLock

from data.parquet.quality import raw_hash, sha256_bytes, sha256_file
from nanochat.corpus import Registry
from nanochat.corpus.documents import DOMAINS, document, token_windows
from nanochat.corpus.registry import VERSION
from nanochat.corpus.review import review
from nanochat.training_ops.quality import _serialized
from nanochat.training_routes.admission import parse_training_row


def _documents(registry, output, name, config):
    if set(config) - {"domains", "fields", "window_tokens", "overlap_tokens", "eos", "tokenizer"}:
        raise ValueError("Unexpected document settings")
    row = registry.datasets[name]
    if row["training_stage"] not in ("base", "cpt", "validation", "test"):
        raise ValueError("Expected a document dataset or its protected split")
    domains = set(config.get("domains", DOMAINS))
    if row["domain"] not in domains:
        raise ValueError("Undeclared document domain")
    window = config.get("window_tokens")
    overlap = config.get("overlap_tokens", 0)
    token_config = config.get("tokenizer")
    if window is None and (overlap or token_config):
        raise ValueError("Set window_tokens before specifying overlap or tokenizer")
    with ExitStack() as resources:
        work = resources.enter_context(TemporaryDirectory(dir=output))
        db = sqlite3.connect(Path(work) / "documents.sqlite")
        resources.callback(db.close)
        db.execute("CREATE TABLE ids (doc TEXT PRIMARY KEY) WITHOUT ROWID")
        full = resources.enter_context((output / "documents.jsonl").open("x", encoding="utf-8"))
        tokenizer = None
        if window is not None:
            if (not isinstance(token_config, dict) or set(token_config) != {"path", "sha256"}
                    or not token_config["sha256"]):
                raise ValueError("Token windows require a local tokenizer snapshot path and SHA256")
            from nanochat.tokenizer import RustBPETokenizer
            tokenizer = RustBPETokenizer.from_directory(token_config["path"], expected_sha256=token_config["sha256"])
            chunks = resources.enter_context((output / "windows.jsonl").open("x", encoding="utf-8"))
        records = windows = unique_tokens = 0
        for source, record in registry.records(name):
            doc = document(source, record, config.get("fields"))
            db.execute("INSERT INTO ids VALUES (?)", (doc["document_id"],))
            print(_serialized(doc), file=full)
            records += 1
            if tokenizer is not None:
                for chunk in token_windows(doc, tokenizer, window_tokens=window, overlap_tokens=overlap,
                                           eos=config.get("eos", "document")):
                    print(_serialized(chunk), file=chunks)
                    windows += 1
                    unique_tokens += len(chunk["tokens"]) - chunk["context_tokens"]
        db.commit()
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Document identity index corruption")
        return dict(dataset_id=name, split=row["split"], documents=records, windows=windows,
                    token_count=unique_tokens if tokenizer is not None else None)


class _BaseWindow:
    """Apply a frozen controller to a complete reviewed training split, in source order.

    To advance, give scripts.learning_review advance a policy with the same curriculum
    config, and input including the saved state, cumulative committed steps and tokens,
    plus any required dev observation. Use its output as the next --curriculum file.
    """
    def __init__(self, spec):
        from nanochat.training_ops.curriculum import Controller

        if not isinstance(spec.get("config"), dict) or set(spec) - {"config", "state"}:
            raise ValueError("Expected a curriculum config and optional checkpoint state")
        self.controller = Controller(**spec)
        state = self.controller.state_dict()
        if self.controller.hard_ratio or state["hard"] or self.controller.config.get("protected_tasks"):
            raise ValueError("BASE document windows do not implement hard replay or protected_tasks")
        if type(state["level"]) is not int:
            raise ValueError("BASE requires an integer curriculum level")
        self.basic = self.other = self.above = 0

    def collect(self, record, doc, spool):
        level = record.raw.get("difficulty") if isinstance(record.raw, dict) else None
        if type(level) is not int or not 0 <= level <= 6:
            raise ValueError(f"Expected integer difficulty 0..6 at {record.path}:{record.position}")
        if not self.controller.eligible({"split": "train", "difficulty": level}):
            self.above += 1
            return
        basic = level <= self.controller.basic
        if basic:
            self.basic += 1
        else:
            self.other += 1
        print("B" if basic else "C", _serialized(dict(doc, difficulty=level)), sep="\t", file=spool)

    def emit(self, spool, output):
        if not self.basic:
            raise ValueError("No eligible reviewed basic training documents for this window")
        ratio = Fraction(str(self.controller.basic_ratio))
        # Exact quota and uniformly spaced ranks avoid prefix bias and full-corpus RAM.
        quota = min(self.other, self.basic * (ratio.denominator - ratio.numerator) // ratio.numerator)
        spool.seek(0)
        seen = kept = 0
        for line in spool:
            kind, payload = line.split("\t", 1)
            if kind == "C":
                seen += 1
                if seen * quota // self.other == (seen - 1) * quota // self.other:
                    continue
            elif kind != "B":
                raise ValueError("Invalid BASE window spool")
            output.write(payload)
            kept += 1
        if seen != self.other or kept != self.basic + quota or self.basic < kept * ratio:
            raise ValueError("BASE curriculum selection count mismatch")
        return dict(config=self.controller.config, state=self.controller.state_dict(),
                    unit="reviewed_train_documents", selection="all_basic_spaced_eligible_v1",
                    above_level=self.above, basic=self.basic, nonbasic=quota, retained=kept,
                    excluded_for_ratio=self.other - quota, actual_basic_ratio=self.basic / kept,
                    next_window="scripts.learning_review advance")


def _base(registry, stage, target, review_dir, splits, inputs, read, curriculum=None):
    """Consume selected reviewed documents, keeping physical splits fixed for BASE."""
    from data.parquet.convert_to_parquet import convert_datasets

    directory = Path(review_dir).resolve(strict=True)
    audit = read(directory / "manifest.json")
    if (audit.get("version") != VERSION or audit.get("operation") != "review"
            or audit["datasets"] != registry.datasets
            or audit["dataset_order"] != list(registry.datasets)
            or audit["summary"]["holdout_conflicts"]):
        raise ValueError("Expected a matching review without strict conflicts among protected splits")
    decisions = directory / "decisions.jsonl"
    inputs[decisions] = audit["artifacts"][decisions.name]
    if decisions.is_symlink() or sha256_file(decisions) != inputs[decisions]:
        raise ValueError("Review decisions changed")
    docs = stage / "documents"
    docs.mkdir()
    names = {name: key for key, name in splits.items()}
    if len(names) != 3:
        raise ValueError("BASE requires three separate datasets")
    domains = {registry.datasets[name]["domain"] for name in names}
    if len(domains) != 1:
        raise ValueError("Use one BASE publication per domain")
    counts = dict.fromkeys(splits, 0)
    window = _BaseWindow(read(curriculum)) if curriculum is not None else None
    summary = dict(rows=counts, datasets=splits, review_dir=str(directory))
    with decisions.open(encoding="utf-8") as stream:
        # Review emits every record once, with protected datasets first.
        selected = (entry for entry in map(parse_training_row, stream) if entry["dataset_id"] in names)
        for name in sorted(registry.datasets, key=lambda n: registry.datasets[n]["split"] == "train"):
            if name not in names:
                continue
            part = names[name]
            item = registry.datasets[name]
            if (item["split"] != ("validation" if part == "val" else part)
                    or item["training_stage"] not in {"base", "cpt"}):
                raise ValueError(f"Expected a BASE or CPT source with the intended split: {name}")
            with ExitStack() as stack:
                output = stack.enter_context((docs / f"{part}.jsonl").open("x", encoding="utf-8"))
                spool = (stack.enter_context(TemporaryFile("w+", dir=stage, encoding="utf-8"))
                         if part == "train" and window is not None else None)
                for source, record in registry.records(name):
                    entry = next(selected, None)
                    doc = document(source, record)
                    expected = dict(dataset_id=name, file=source["path"], file_sha256=source["sha256"],
                                    position=record.position, split=source["split"],
                                    document_id=doc["document_id"], record_sha256=raw_hash(record.raw),
                                    text_sha256=raw_hash(doc["text"]))
                    if not entry or any(entry[k] != v for k, v in expected.items()):
                        raise ValueError(f"Unbound review row: {name}:{record.position}")
                    if part == "train" and entry["decision"] in ("review", "quarantine"):
                        continue
                    if entry["decision"] != ("keep" if part == "train" else "holdout"):
                        raise ValueError("Unexpected decision or split")
                    if spool is not None:
                        window.collect(record, doc, spool)
                        continue
                    print(_serialized(doc), file=output)
                    counts[part] += 1
                if spool is not None:
                    summary["curriculum"] = window.emit(spool, output)
                    counts[part] = summary["curriculum"]["retained"]
        if next(selected, None) is not None:
            raise ValueError("Unexpected extra review rows")
    options = dict(name="base", path="documents", format="jsonl", domain=domains.pop(),
                   group_field="document_id", duplicate_policy="error_cross_split",
                   split_files={key: f"{key}.jsonl" for key in splits})
    manifest, = convert_datasets({"datasets": [options]}, stage, stage)
    if manifest["rows_skipped"] or {k: v["rows"] for k, v in manifest["splits"].items()} != counts:
        raise ValueError("Conversion did not preserve selected document counts")
    # Rebase only absolute provenance paths as the entire staged root is renamed.
    manifest["source"] = str(target / "documents")
    for source in manifest["files"]:
        source["path"] = str(target / "documents" / source["source_file"])
    (stage / "base" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return summary


def publish(operation, config, output, *, options=None, dataset_id=None,
            review_dir=None, train=None, validation=None, test=None, curriculum=None):
    """New output directory only. Never put publication or temporary files inside a source."""
    inputs = {}

    def read(path):
        path = Path(path).resolve(strict=True)
        raw = path.read_bytes()
        inputs[path] = sha256_bytes(raw)
        return parse_training_row(raw)

    registry = Registry.from_config(read(config))
    if curriculum is not None and operation != "base":
        raise ValueError("--curriculum requires the base subcommand")
    settings = read(options) if options else {}
    target = Path(output).absolute()
    if target.is_symlink():
        raise FileExistsError(target)
    for item in registry.datasets.values():
        if item["files"] and target.resolve().is_relative_to(Path(item["source_path"])):
            raise ValueError("Output cannot be under a registered input")
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"), TemporaryDirectory(dir=target.parent) as work:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage = Path(work) / "publish"
        stage.mkdir()
        if operation == "review":
            summary = review(registry, stage, settings)
        elif operation == "base":
            summary = _base(registry, stage, target.resolve(), review_dir,
                            dict(train=train, val=validation, test=test), inputs, read, curriculum)
        elif operation == "documents":
            summary = _documents(registry, stage, dataset_id, settings)
        elif operation == "register":
            summary = dict(registered=len(registry.datasets),
                           unbound=[name for name, item in registry.datasets.items() if not item["files"]])
        else:
            raise ValueError("Unknown corpus operation")
        artifacts = {}
        for file in sorted(stage.rglob("*")):
            if file.is_dir():
                continue
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
            artifacts[file.relative_to(stage).as_posix()] = sha256_file(file)
        registry.check_snapshot()
        if any(sha256_file(path) != sha for path, sha in inputs.items()):
            raise ValueError("Configuration changed during publication")
        manifest = dict(version=VERSION, operation=operation, summary=summary,
                        created_at=datetime.now(timezone.utc).isoformat(), artifacts=artifacts,
                        datasets=registry.datasets, dataset_order=list(registry.datasets), options=settings,
                        config_sha256={p.as_posix(): digest for p, digest in inputs.items()})
        with (stage / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        stage.rename(target)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("register", "review", "documents", "base"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=Path("configs/data/corpus_registry.json"))
        command.add_argument("--output", type=Path, required=True)
        if name == "documents":
            command.add_argument("--dataset-id", required=True)
            command.add_argument("--documents", dest="options", type=Path, default=Path("configs/data/base_corpus.json"))
        if name == "review":
            command.add_argument("--quality", dest="options", type=Path, default=Path("configs/data/corpus_quality.json"))
        if name == "base":
            command.add_argument("--review-dir", type=Path, required=True)
            command.add_argument(
                "--curriculum", type=Path,
                help="Optional config/state JSON from scripts.learning_review advance. Only train keep "
                     "rows are scheduled. Supply integer difficulty 0..6 per row. Basic ratio counts "
                     "documents, not tokens. Advance the next window only from committed global counters.")
            for split in ("train", "validation", "test"):
                command.add_argument("--" + split, required=True)
    summary = publish(**vars(parser.parse_args()))
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
