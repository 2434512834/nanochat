"""Check accepted dialogues. Pass --source to also reconcile quarantine and original rows.

Run with python -m scripts.check_clean_dialogues ROOT --workers 6.
Counts are per offending row and criterion. They can overlap. The default
scan keeps held-out identities and one Arrow batch per worker. Optional
source reconciliation then compares one original shard and its outputs at a time.
"""
import argparse
import json
import multiprocessing
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from data import text_signals
from data.parquet.dialogue_reconciliation import (
    ReconciliationError,
    reconcile_dialogues,
)
from data.parquet.quality import normalized_hash, verify_manifest

_COLUMNS = ("text", "turns", "normalized_sha256", "pairs", "form", "category", "sample_id")
_CLASSIFICATION = ("reason", "hits", "odd_tail", "language", "topic", "labels")
_SPLITS = ("test", "val", "train")


def _compact(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def _check_classification(row, errors):
    """Check published annotations without requiring them on legacy shards."""
    if "reason" in row and row["reason"] != "":
        errors["reason"] += 1
    if "hits" in row and row["hits"] != []:
        errors["hits"] += 1
    if "odd_tail" in row and row["odd_tail"] is not bool(len(row["turns"]) % 2):
        errors["odd_tail"] += 1
    if "topic" in row and row["topic"] != "dialogue":
        errors["topic"] += 1
    if "language" in row:
        language, form = row["language"], row["form"]
        if language not in ("zh", "en", "mixed", "other") or row["category"] != f"{language}_{form}":
            errors["language"] += 1
        if "labels" in row and (not isinstance(row["labels"], list) or row["labels"][:2] != [language, form]):
            errors["labels"] += 1


def _scan(path, held, save=None):
    """Compare against previous splits only. Preserve role boundaries in SFT keys."""
    rows, errors = 0, Counter()
    with pq.ParquetFile(path) as reader:
        names = reader.schema_arrow.names
        if not set(_COLUMNS).issubset(names):
            return 0, Counter(missing_columns=1)
        columns = [*_COLUMNS, *(name for name in _CLASSIFICATION if name in names)]
        for batch in reader.iter_batches(batch_size=4096, columns=columns, use_threads=False):
            for row in batch.to_pylist():
                text, turns, digest, pairs, form, category, sample = (row[k] for k in _COLUMNS)
                rows += 1
                if not isinstance(sample, str) or not sample.strip():
                    errors["sample_id"] += 1
                if category != path.parent.name:
                    errors["category"] += 1
                if (not isinstance(turns, list) or len(turns) < 2
                        or any(not isinstance(s, str) or not text_signals.has_visible_text(s) for s in turns)):
                    errors["turns"] += 1
                    continue
                _check_classification(row, errors)
                count = len(turns) // 2
                if type(pairs) is not int or pairs != count:
                    errors["pairs"] += 1
                if form != ("multi_turn" if count > 1 else "single_turn"):
                    errors["form"] += 1
                if text != "\n".join(turns):
                    errors["text"] += 1
                if not isinstance(text, str) or digest != normalized_hash(text):
                    errors["normalized_sha256"] += 1
                if not isinstance(text, str):
                    continue
                if text_signals.INVALID_DIALOGUE_CHARACTER.search(text):
                    errors["invalid_character"] += 1
                if text_signals.CHAT_MARKER.search(text):
                    errors["chat_marker"] += 1
                flat = _compact(text)
                # An odd final user utterance is part of BASE text but receives no SFT reply.
                complete = tuple(_compact(s) for s in turns[:2 * count])
                # A shared history prefix always includes the first question,
                # itself a checked prompt. Never index later questions alone.
                first_question = complete[0]
                for name, (texts, conversations, contexts) in held.items():
                    if flat in texts:
                        errors[f"flat_vs_{name}"] += 1
                    if complete in conversations:
                        errors[f"sft_vs_{name}"] += 1
                    if first_question in contexts:
                        errors[f"prompt_vs_{name}"] += 1
                if save is not None:
                    save[0].add(flat)
                    save[1].add(complete)
                    save[2].add(first_question)
    if not rows:
        errors["empty_shard"] += 1
    return rows, errors


def _init_worker(held):
    global _worker_held
    _worker_held = held


def _train_shard(path):
    return _scan(path, _worker_held)


def check(root, workers=1, *, source=None):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    accepted = Path(root) / "accepted"
    manifest = accepted / "manifest.json"
    if manifest.exists() or manifest.is_symlink() or (Path(root) / "catalog.json").exists():
        try:
            verify_manifest(accepted, reject_cross_split=True, require_split_identities=False)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            return {"status": "FAIL", "splits": {}, "errors": {"manifest": 1}, "error_type": type(exc).__name__}
    paths = {split: [] for split in _SPLITS}
    errors, totals, held = Counter(), {}, {}
    for path in sorted(accepted.rglob("*.parquet")):
        parts = path.relative_to(accepted).parts
        if len(parts) != 3 or parts[0] not in paths or not path.resolve().is_relative_to(accepted.resolve()):
            errors["unexpected_path"] += 1
            continue
        paths[parts[0]].append(path)

    def tally(split, results):
        total = 0
        for rows, issues in results:
            total += rows
            errors.update({f"{split}/{key}": count for key, count in issues.items()})
        totals[split] = {"rows": total, "shards": len(paths[split])}
        if not total:
            errors[f"{split}/empty_split"] += 1

    for split in ("test", "val"):
        index = (set(), set(), set())
        tally(split, (_scan(path, held, index) for path in paths[split]))
        held[split] = index
    if workers == 1 or not paths["train"]:
        tally("train", (_scan(path, held) for path in paths["train"]))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(paths["train"])),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(held,)) as pool:
            tally("train", pool.map(_train_shard, paths["train"]))
    report = {"status": "FAIL" if errors else "PASS", "splits": totals, "errors": dict(errors)}
    if source is not None and not errors:
        try:
            report["reconciliation"] = reconcile_dialogues(root, source)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            code = str(exc) if isinstance(exc, ReconciliationError) else "reconciliation"
            report.update(status="FAIL", errors={code: 1}, error_type=type(exc).__name__)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, help="Original Parquet dataset directory passed to clean_dialogues")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        report = check(args.root, args.workers, source=args.source)
    except (ValueError, OSError, RuntimeError) as exc:
        # An Arrow exception may include offending data. Never emit it as a sample.
        report = {"status": "BLOCKED", "error_type": type(exc).__name__}
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
