"""Scan pinned MiniMind review rows or export individually approved local SFT examples."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata

from filelock import FileLock

from data.parquet.quality import raw_hash, sample_identity, sha256_bytes, sha256_file
from data.review_candidates import Reject, convert, prompts
from nanochat.agent.protocol import serialize
from nanochat.chat_protocol import chat_protocol_record
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from nanochat.training_ops.quality_index import QualityIndex
from nanochat.training_ops.quality_rules import configuration, invalid_value
from nanochat.training_routes.admission import parse_training_row, required_text, reward_question_key
from scripts.prepare_downloads import adapt

FORMAT = "minimind-review-v1"


def _line(value):
    return (serialize(value) + "\n").encode()


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Required lowercase SHA256")
    return value


def _check_source(path, expected):
    if path.is_symlink() or not path.is_file() or sha256_file(path) != _sha(expected):
        raise ValueError(f"Source SHA256 or type mismatch: {path}")


@contextmanager
def _publish(output, inputs):
    """Stage on the target filesystem, recheck inputs and publish under an exclusive lock."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0), TemporaryDirectory(dir=output.parent) as tmp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage = Path(tmp) / "publish"
        stage.mkdir()
        yield stage
        for path, expected in inputs:
            _check_source(path, expected)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)


def _rows(path, expected):
    """Hash the actual bytes consumed, including all physical line terminators."""
    _sha(expected)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Unexpected input: {path}")
    digest = sha256()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                row = parse_training_row(raw.decode("utf8"))
                if invalid_value(row):
                    raise ValueError("Invalid Unicode or number")
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"Invalid JSON at {path}:{number}") from exc
            yield number, raw, row
    if digest.hexdigest() != expected:
        raise ValueError(f"Input SHA256 mismatch: {path}")


def _options(config):
    required = {"source_sha256", "index_sha256", "kinds", "max_seq_len", "min_reasoning_chars",
                "seed", "dev_permyriad", "quality"}
    if required - config.keys() or config.keys() - required - {"vocab_size"}:
        raise ValueError("Missing or unexpected candidate configuration field")
    if "vocab_size" in config and (type(config["vocab_size"]) is not int or config["vocab_size"] < 1):
        raise ValueError("Invalid expected vocabulary size")
    kinds = config["kinds"]
    if (not isinstance(kinds, list) or not kinds or not all(k in ("reasoning", "tools") for k in kinds)
            or len(kinds) != len(set(kinds)) or type(config["seed"]) is not int
            or any(type(config[k]) is not int or config[k] < 1 for k in (
                "max_seq_len", "min_reasoning_chars", "dev_permyriad")) or config["dev_permyriad"] >= 10000):
        raise ValueError("Invalid candidate selection or budget")
    quality = config["quality"]
    if (not isinstance(quality, dict) or quality.keys() - {"reject", "rules", "repeat_chars", "min_han_ratio",
            "max_digit_ratio", "max_punctuation_ratio", "near_method", "near_threshold", "max_candidates"}):
        raise ValueError("Invalid candidate quality settings")
    opts = configuration(quality)
    if opts["near_method"] == "off" or set(opts["reject"]) - {
            "max_chars", "min_chars", "max_control_ratio", "max_replacement_ratio", "mojibake", "html",
            "advertising", "possible_sensitive", "repeated_chars", "repeated_paragraph", "digit_ratio",
            "punctuation_ratio", "language_ratio"}:
        raise ValueError("Unsupported candidate rejection or leakage policy")
    return opts


def _group(questions, config):
    key = reward_question_key(questions[0]).hex()
    bucket = int(raw_hash([config["seed"], key]), 16) % 10000
    return key, "dev" if bucket < config["dev_permyriad"] else "train"


def scan(source, index, config, tokenizer, output):
    options = _options(config)
    specials = {k: tokenizer.encode_special(k) for k in SPECIAL_TOKENS}
    size = tokenizer.get_vocab_size()
    if size != config.get("vocab_size", size):
        raise ValueError(f"Expected {config['vocab_size']} tokenizer entries, got {size}")
    if (tokenizer.get_bos_token_id() != specials["<|bos|>"]
            or len(set(specials.values())) != len(specials)
            or any(type(v) is not int or not 0 <= v < size for v in specials.values())):
        raise ValueError("Expected distinct bound special IDs within the tokenizer vocabulary")
    source_sha, index_sha = config["source_sha256"], config["index_sha256"]
    reasons, categories = defaultdict(Counter), Counter()
    with _publish(output, [(source, source_sha), (index, index_sha)]) as stage:
        with (stage / "candidates.jsonl").open("xb") as candidates, (
                stage / "audit.jsonl").open("xb") as audit, closing(_rows(index, index_sha)) as refs:
            for number, raw, original in _rows(source, source_sha):
                kind, plain = adapt(original, "sft")
                categories[kind] += 1
                if plain is not None:
                    continue
                # Require a complete join, including the non-target other_schema rows.
                ref = next(refs, (None, None, {}))[2]
                if type(ref.get("source_line")) is not int or ref != dict(source_line=number, reason=kind):
                    raise ValueError(f"Review index disagrees with source at line {number}")
                record = dict(source_line=number, source_line_sha256=sha256_bytes(raw), kind=kind)
                try:
                    if kind not in config["kinds"]:
                        raise Reject("disabled" if kind in ("reasoning", "tools") else "unsupported")
                    row = convert(original, kind, tokenizer, quality=options,
                                  max_seq_len=config["max_seq_len"], min_reasoning_chars=config["min_reasoning_chars"])
                except Reject as exc:
                    code = str(exc)
                else:
                    group, split = _group(list(prompts(row)), config)
                    data = _line(dict(row, **record, sample_id=sample_identity(source_sha, number),
                                      group_id=group, split=split))
                    candidates.write(data)
                    record.update(candidate_sha256=sha256_bytes(data), split=split)
                    code = "needs_review"
                reasons[kind][code] += 1
                audit.write(_line(dict(record, reason=code)))
            if next(refs, None) is not None or not categories or not reasons:
                raise ValueError("Empty source/index or extra review index row")
        files = {p.name: sha256_file(p) for p in sorted(stage.iterdir())}
        report = dict(format=FORMAT, config=config, tokenizer_sha256=sha256_bytes(tokenizer.to_snapshot_bytes()),
                      special_tokens=specials, chat_protocol=chat_protocol_record(), source_counts=categories,
                      decisions=reasons,
                      files=files, status="REVIEW_ONLY")
        (stage / "manifest.json").write_bytes(_line(report))
    return report


def _selected(scan_dir, report, approvals, approval_sha, split, decisions, counts):
    """Two bounded-memory passes, dev first. Omitted candidate lines are never approved."""
    with closing(_rows(approvals, approval_sha)) as labels:
        label = next(labels, (None, None, None))[2]
        for _, raw, row in _rows(scan_dir / "candidates.jsonl", report["files"]["candidates.jsonl"]):
            pos = row["source_line"]
            verdict = "unreviewed"
            if label is not None and label.get("source_line") == pos:
                if (set(label) != {"source_line", "candidate_sha256", "decision", "reviewer"}
                        or type(label["source_line"]) is not int or label["candidate_sha256"] != sha256_bytes(raw)
                        or label["decision"] not in ("keep", "reject")):
                    raise ValueError(f"Invalid or stale review at source line {pos}")
                verdict = label["decision"]
                row["reviewer"] = required_text(label["reviewer"], "reviewer")
                label = next(labels, (None, None, None))[2]
            if row["split"] != split:
                continue
            if verdict == "keep":
                yield row
            else:
                counts[row["kind"]][verdict] += 1
                decisions.write(_line(dict(source_line=pos, split=split, decision=verdict)))
        if label is not None:
            raise ValueError("Unknown, duplicated or unordered review label")


def _protected(row):
    if "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("Expected protected chat messages")
        questions = [required_text(m["content"], "question") for m in messages if m.get("role") == "user"]
        if not questions:
            raise ValueError("Missing protected user turn")
        return questions
    return [required_text(row.get("prompt", row.get("question")), "protected question")]


def _index_questions(index, questions, ref, *, protect=False):
    """Check all original questions across splits, and the full prompt sequence within a split."""
    digests = [reward_question_key(q).hex() for q in questions]
    if index.register("history", raw_hash(digests), ref) and not protect:
        return "duplicate_history"
    for q, key in zip(questions, digests, strict=True):
        matches = index.register("question", key, ref)
        if not protect and any(split != ref[0] for split, _, _ in matches):
            return "cross_split_question"
        text = "".join(unicodedata.normalize("NFKC", q).split())
        matches = index.register("compact_question", raw_hash(text), ref)
        if matches:
            # The first witness already populated the near index for this text.
            if not protect and any(split != ref[0] for split, _, _ in matches):
                return "cross_split_question"
            continue
        for _, (split, _, _), _, _ in index.similar(text, {}, ref):
            if not protect and split != ref[0]:
                return "near_cross_split"
    return "keep"


def _partition(stage, scan_dir, report, approvals, approval_sha, protect, db):
    index = QualityIndex(db, _options(report["config"]))
    db.execute("BEGIN")
    counts, totals = defaultdict(Counter), defaultdict(Counter)
    for i, (path, expected) in enumerate(protect, 1):
        n = 0
        for n, _, row in _rows(path, expected):
            _index_questions(index, _protected(row), ("protected", i, n), protect=True)
        if not n:
            raise ValueError("Empty protected questions file")
    with (stage / "decisions.jsonl").open("xb") as decisions:
        for split in ("dev", "train"):
            with (stage / f"{split}.jsonl").open("xb") as out:
                for row in _selected(scan_dir, report, approvals, approval_sha, split, decisions, counts):
                    pos = row["source_line"]
                    db.execute("SAVEPOINT candidate")
                    verdict = _index_questions(index, list(prompts(row)), (split, 0, pos))
                    if verdict != "keep":
                        db.execute("ROLLBACK TO candidate")
                    else:
                        out.write(_line(row))
                        totals[split].update(rows=1, inputs=row["inputs"], supervised=row["supervised"])
                    db.execute("RELEASE candidate")
                    if pos % 10000 == 0:
                        db.commit()
                        db.execute("BEGIN")
                    decisions.write(_line(dict(source_line=pos, split=split, decision=verdict)))
                    counts[row["kind"]][verdict] += 1
            if not totals[split]["rows"]:
                raise ValueError(f"No approved {split} examples after leakage filtering")
    db.commit()
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("Candidate index failed integrity check")
    return dict(counts=counts, totals=totals, near=index.near)


def export(scan_dir, scan_sha, approvals, approval_sha, output, *, protect=()):
    manifest = scan_dir / "manifest.json"
    raw = manifest.read_bytes()
    if sha256_bytes(raw) != _sha(scan_sha):
        raise ValueError("Review manifest SHA256 mismatch")
    report = parse_training_row(raw)
    if (report["format"] != FORMAT or report["status"] != "REVIEW_ONLY"
            or report["chat_protocol"] != chat_protocol_record()
            or set(report["files"]) != {"candidates.jsonl", "audit.jsonl"}):
        raise ValueError("Unexpected review manifest")
    inputs = [(manifest, scan_sha), (approvals, approval_sha), *protect]
    inputs.extend((scan_dir / name, expected) for name, expected in report["files"].items())
    with _publish(output, inputs) as stage:
        with closing(sqlite3.connect(stage.parent / "quality.sqlite")) as db:
            summary = _partition(stage, scan_dir, report, approvals, approval_sha, protect, db)
        files = {p.name: sha256_file(p) for p in sorted(stage.iterdir())}
        result = dict(format="minimind-sft-v1", scan_sha256=scan_sha, approvals_sha256=approval_sha,
                      protected_sha256=[h for _, h in protect], config=report["config"],
                      tokenizer_sha256=report["tokenizer_sha256"], special_tokens=report["special_tokens"],
                      chat_protocol=report["chat_protocol"],
                      files=files, **summary)
        (stage / "manifest.json").write_bytes(_line(result))
    return result


def freeze(dataset, manifest_sha, tokenizer, output):
    """Bind the exact reviewed bytes, context budget and tokenizer before making a replayable plan."""
    from nanochat.local_recipe import build

    manifest = dataset / "manifest.json"
    raw = manifest.read_bytes()
    report = parse_training_row(raw)
    if (sha256_bytes(raw) != _sha(manifest_sha) or report["format"] != "minimind-sft-v1"
            or report["chat_protocol"] != chat_protocol_record()
            or report["tokenizer_sha256"] != sha256_bytes(tokenizer.to_snapshot_bytes())
            or report["special_tokens"] != {k: tokenizer.encode_special(k) for k in SPECIAL_TOKENS}):
        raise ValueError("Export manifest, tokenizer or chat protocol mismatch")
    bound = {name: report["files"][name] for name in ("train.jsonl", "dev.jsonl")}
    bound["manifest.json"] = manifest_sha
    spec = dict(seed=report["config"]["seed"], samples=report["totals"]["train"]["rows"],
                field="source_id", weights={"reviewed": 1}, freeze_sources=True,
                sources=[dict(id="reviewed", kind="jsonl", path=str(dataset.resolve()), files=bound)])
    inputs = [(dataset / name, expected) for name, expected in report["files"].items()]
    with _publish(output, [*inputs, (manifest, manifest_sha)]) as stage:
        plan, _, _ = build(spec, tokenizer, report["config"]["max_seq_len"] + 1)
        (stage / "recipe.json").write_bytes(_line(plan))
    return dict(recipe_sha256=plan["recipe_sha256"], distribution=plan["distribution"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    inspect = modes.add_parser("scan")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("index", type=Path)
    inspect.add_argument("--config", type=Path, default=Path("configs/data/review_candidates.json"))
    release = modes.add_parser("export")
    release.add_argument("scan_dir", type=Path)
    release.add_argument("approvals", type=Path)
    release.add_argument("--scan-sha256", required=True)
    release.add_argument("--approvals-sha256", required=True)
    release.add_argument("--protect", nargs=2, action="append", default=[], metavar=("JSONL", "SHA256"))
    plan = modes.add_parser("freeze")
    plan.add_argument("dataset", type=Path)
    plan.add_argument("--manifest-sha256", required=True)
    for mode in (inspect, plan):
        mode.add_argument("--tokenizer", type=Path, required=True)
        mode.add_argument("--tokenizer-sha256", required=True)
    for mode in (inspect, release, plan):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode != "export":
        tok = RustBPETokenizer.from_directory(args.tokenizer, expected_sha256=args.tokenizer_sha256)
    if args.mode == "scan":
        result = scan(args.source, args.index, parse_training_row(args.config.read_bytes()), tok, args.output)
    elif args.mode == "freeze":
        result = freeze(args.dataset, args.manifest_sha256, tok, args.output)
    else:
        result = export(args.scan_dir, args.scan_sha256, args.approvals, args.approvals_sha256, args.output,
                        protect=[(Path(p), h) for p, h in args.protect])
    if args.mode != "freeze":
        result = dict(result, manifest_sha256=sha256_file(args.output / "manifest.json"))
    print(serialize(result))


if __name__ == "__main__":
    main()
