"""Local corpus and split audit shared by the training recipe and offline CLI."""

import codecs
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.dataset_reader import DatasetRecord, detect_format, iter_records
from data.parquet.quality import NORMALIZATION_VERSION, normalized_hash, raw_hash, sha256_file
from data.session_identity import SESSION_VERSION, compact_hash, session_keys
from data.text_fields import text_fields, valid_names
from data.text_signals import has_visible_text
from data.document_identity import document_ids
from nanochat.training_routes.admission import required_text, reward_question_key
from .quality_index import QualityIndex
from .quality_rules import (GROUPS, LONG_TYPES, ORIGINS, SESSION_KEYS, STRICT, STRUCTURAL, configuration,
                            content, invalid_value, python_stats, signals, split_name)

VERSION = "training-quality-v3"
PROVENANCE = ("source_id", "dataset_name", "dataset_version", "license", "language", "domain",
              "task", "created_at", "parent_dataset", "origin", "long_type", "stage")
READER_KEYS = {
    "json": {"encoding", "records_path", "json_layout"}, "jsonl": {"encoding"},
    "txt": {"encoding", "text_mode", "separator"},
    "csv": {"encoding", "delimiter", "quotechar", "column_names", "has_header"},
    "tsv": {"encoding", "delimiter", "quotechar", "column_names", "has_header"},
    "parquet": {"columns", "batch_size"},
    "xlsx": {"sheet", "column_names", "has_header"}, "xls": {"sheet", "column_names", "has_header"},
}
COMMON_READER_KEYS = {"format", "record_type", "text_field", "text_columns"}


def validate_file_source(source, label):
    for field in ("source_id", "split", "path"):
        value = source.get(field)
        if field == "path" and isinstance(value, Path):
            continue
        required_text(value, f"{label}.{field}")
    try:
        split_name(source["split"])
    except ValueError as error:
        raise ValueError(f"{label}.split: {error}") from None
    reader = source.get("reader", {})
    if not isinstance(reader, dict):
        raise ValueError(f"{label}.reader must be a mapping")
    try:
        fmt = detect_format(source["path"], reader.get("format"))
        text_fields(reader)
    except ValueError as error:
        raise ValueError(f"{label}.reader: {error}") from None
    for key in sorted((COMMON_READER_KEYS | READER_KEYS[fmt]) & source.keys()):
        raise ValueError(f"{label}.{key} belongs under {label}.reader")
    for key in sorted(reader.keys() - (COMMON_READER_KEYS | READER_KEYS[fmt]), key=str):
        raise ValueError(f"{label}.reader.{key} is unsupported for {fmt}")
    choices = {"record_type": ("text", "dialogue_turns"), "text_mode": ("line", "file", "full", "separator"),
               "json_layout": ("auto", "object", "array", "lines")}
    for key, values in choices.items():
        if key in reader and reader[key] not in values:
            raise ValueError(f"{label}.reader.{key} must be one of {', '.join(values)}")
    for key in ("columns", "column_names"):
        if key in reader and not valid_names(reader[key]):
            raise ValueError(f"{label}.reader.{key} must contain distinct nonempty field names")
    for key in ("delimiter", "quotechar"):
        if key in reader and (not isinstance(reader[key], str) or len(reader[key]) != 1):
            raise ValueError(f"{label}.reader.{key} must contain one character")
    if "batch_size" in reader and (type(reader["batch_size"]) is not int or reader["batch_size"] <= 0):
        raise ValueError(f"{label}.reader.batch_size must be a positive integer")
    if "has_header" in reader and type(reader["has_header"]) is not bool:
        raise ValueError(f"{label}.reader.has_header must be a boolean")
    if reader.get("has_header") is False and "column_names" not in reader:
        raise ValueError(f"{label}.reader.column_names is required when has_header is false")
    if "encoding" in reader:
        encoding = required_text(reader["encoding"], f"{label}.reader.encoding")
        if encoding.lower() != "auto":
            try:
                codecs.lookup(encoding)
            except LookupError:
                raise ValueError(f"{label}.reader.encoding is not a known codec") from None
    if "records_path" in reader:
        path = reader["records_path"]
        keys = (path.split(".") if path else ()) if isinstance(path, str) else path
        if (not isinstance(keys, (list, tuple)) or any(not isinstance(k, str) or not k for k in keys)
                or keys and reader.get("json_layout") in ("object", "lines")):
            raise ValueError(f"{label}.reader.records_path requires named keys and an array layout")
    if reader.get("text_mode") == "separator" and (
        not isinstance(reader.get("separator"), str) or not reader["separator"]
    ):
        raise ValueError(f"{label}.reader.separator must be a nonempty string")


def _serialized(value, field="$"):
    """Keep exact JSON decimals. Do not silently remove or stringify unknown Parquet types."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Non-finite decimal")
        return str(value)
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError(f"{field}: expected string field names")
        return "{" + ",".join(json.dumps(k) + ":" + _serialized(v, f"{field}.{k}")
                              for k, v in value.items()) + "}"
    if isinstance(value, (tuple, list)):
        return "[" + ",".join(_serialized(v, f"{field}[{i}]") for i, v in enumerate(value)) + "]"
    if type(value) not in (type(None), bool, int, float, str):
        raise ValueError(f"{field}: unsupported export type {type(value).__name__}")
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _stream(source, files):
    if files:
        yield from iter_records(source["path"], source.get("reader"))
    else:
        for pos, raw in enumerate(source["rows"], 1):
            yield DatasetRecord(Path("."), pos, raw)


def _divide(a, b):
    return a / b if b else None


def _identities(row, text, pairs, paragraphs, cfg, task, issues, *, selected_text):
    keys = {
        ("raw", raw_hash(text)), ("sample", raw_hash(row)), ("normalized", normalized_hash(text)),
    }
    if pairs:
        keys.add(("dialogue", raw_hash(pairs)))
    if cfg["session_isolation"]:
        keys.update(session_keys(text, pairs))
    for prompt, answer in pairs:
        keys.update({("prompt", raw_hash(prompt)), ("normalized_prompt", normalized_hash(prompt)),
                     ("reward_prompt", reward_question_key(prompt).hex()), ("qa", raw_hash([prompt, answer]))})
    if pairs and isinstance(row.get("prompt"), str) and row["prompt"].strip():
        keys.add(("prompt", raw_hash(row["prompt"])))
    # Joining chat turns with newlines does not turn a short label into a
    # standalone paragraph. Keep prompts, full QA keys and explicit blocks.
    short_labels = Counter()
    if not selected_text:
        short_labels.update(answer for _, answer in pairs if len(answer.strip()) < cfg["answer_min_chars"])
    for paragraph in paragraphs:
        if "paragraph" not in cfg["block_cross"] and short_labels[paragraph]:
            short_labels[paragraph] -= 1
            continue
        keys.add(("paragraph", normalized_hash(paragraph)))
    width = cfg["fragment_chars"]
    for start in range(0, len(text) - width + 1, max(1, width // 2)):
        keys.add(("fragment", normalized_hash(text[start:start + width])))
    try:
        keys.update(("document", raw_hash(doc)) for doc in document_ids(row))
    except ValueError:
        issues.add("invalid_metadata")
    for field, kind in GROUPS.items():
        if kind == "document":
            continue
        value = row.get(field)
        if value is None:
            continue
        if (field == "sample_id" and "source_index" in row
                and value == json.dumps([row.get("source_id"), row["source_index"]], ensure_ascii=False)):
            # local_recipe uses a split-local ordinal when an external sample ID is absent.
            continue
        if isinstance(value, (list, dict)) and kind in ("operations", "entities", "operands", "logic"):
            encoded = value
        elif type(value) in (str, int) and str(value).strip():
            encoded = str(value).strip() if cfg["session_isolation"] else str(value)
        else:
            issues.add("invalid_metadata")
            continue
        keys.add((kind, raw_hash(encoded)))
    fields = cfg["task_groups"].get(task)
    if fields:
        if any(row.get(f) in (None, "", [], {}) for f in fields):
            issues.add("missing_group")
        else:
            keys.add(("task_group", raw_hash([task, *[row[f] for f in fields]])))
    return sorted(keys)


def _extract(item, source, issues, session_isolation):
    raw = item.raw
    row = raw if isinstance(raw, dict) else {"text": raw}
    reader = source.get("reader") or {}
    explicit_text = reader.get("record_type") == "text" or any(
        key in reader for key in ("text_field", "text_columns")
    )
    if session_isolation and item.turns is not None:
        row = dict(row, turns=list(item.turns))
    if item.error:
        # JSON dialogue rows have no generic "text" column. Only handle that
        # normalization error when an alternate, explicitly recognized schema exists.
        alt = {"messages", "turns", "prompt", "question"} & row.keys()
        fallback = (not explicit_text and reader.get("record_type", "text") == "text"
                    and not item.fatal and isinstance(raw, dict) and "text" not in raw and alt)
        if not fallback:
            if "encoding" in item.error:
                issues.add("invalid_encoding")
            elif "non-empty text" in item.error:
                issues.add("empty_text")
            elif "Unicode" in item.error:
                issues.add("invalid_unicode")
            else:
                issues.add("invalid_format")
                if item.error.startswith("Missing text field:"):
                    issues.add("missing_text_field")
                elif item.error == "Text fields must contain strings":
                    issues.add("invalid_text_field_type")
    if issue := invalid_value(raw):
        issues.add(issue)
    if "split" in row:
        try:
            if split_name(row["split"]) != source["split"]:
                issues.add("invalid_split")
        except ValueError:
            issues.add("invalid_split")
    if issues & STRUCTURAL:
        return row, "", []
    if item.turns is not None:
        text, pairs = content({"turns": list(item.turns)}, item.text, issues)
    elif explicit_text and item.text is not None:
        # Named text columns govern admission. Valid auxiliary QA can still
        # contribute prompt and session identities, even on a text record.
        auxiliary = set()
        _, pairs = content(row, item.text, auxiliary)
        if auxiliary & STRUCTURAL:
            pairs = []
        text = item.text
    else:
        text, pairs = content(row, item.text, issues)
    if not has_visible_text(text):
        issues.add("empty_text")
    return row, text, pairs


class _Audit:
    def __init__(self, db, cfg, output):
        self.cfg, self.output = cfg, output
        self.index = QualityIndex(db, cfg)
        self.block_cross = STRICT | set(cfg["block_cross"])
        if cfg["session_isolation"]:
            self.block_cross.update(SESSION_KEYS)
        self.rejected = STRUCTURAL | set(cfg["reject"])
        self.sources, self.blockers, self.warnings = [], [], []
        self.examples, self.leaks, self.duplicates = [], Counter(), Counter()
        self.origins = defaultdict(Counter)
        self.stage_matches = defaultdict(Counter)
        self.expected = {}

    def _register(self, kind, digest, ref, source):
        stage = (source.get("stage") or source["source_id"]) if self.cfg["session_isolation"] else ""
        for prior in self.index.register(kind, digest, ref, stage):
            if self.cfg["session_isolation"]:
                first = self.sources[prior[1]]
                key = (first["stage"] or first["source_id"], prior[0], stage, ref[0])
                self.stage_matches[key][kind] += 1
            yield prior

    def _match(self, kind, prior, ref, issues, score=None):
        cross = prior[0] != ref[0]
        if cross:
            self.leaks[kind] += 1
        else:
            self.duplicates[kind] += 1
        issues.add("gold_in_prompt" if kind == "gold_in_prompt" else "duplicate_" + kind)
        if len(self.examples) < self.cfg["examples"] or (
                cross and sum(e["cross_split"] for e in self.examples) < self.cfg["examples"]):
            self.examples.append(dict(kind=kind, first=list(prior), second=list(ref),
                                      cross_split=cross, score=score))
        return cross and kind in self.block_cross

    def _inspect(self, row, text, pairs, ref, source, stats, issues, *, selected_text, alternate_text, tail):
        paragraphs, metrics = signals(text, self.cfg, issues, row=row)
        stats["signals"].update(metrics)
        origin = row.get("origin", source.get("origin", "UNKNOWN"))
        long_type = row.get("long_type", source.get("long_type", "unknown"))
        task = row.get("task", source.get("task", "unknown"))
        if (not isinstance(origin, str) or origin not in ORIGINS
                or not isinstance(long_type, str) or long_type not in LONG_TYPES
                or not isinstance(task, str) or not task.strip()):
            issues.add("invalid_metadata")
            return False, (), set()
        if long_type == "concatenated":
            issues.add("concatenated")
        if task == "long" and long_type == "unknown":
            issues.add("unknown_long_type")
        stats["long_types"][long_type] += 1
        stats["tasks"][task] += 1
        bucket = self.origins[(ref[0], origin)]
        bucket_id = ref[0] + "/" + origin
        bucket["rows"] += 1
        bucket["sources"] += self.index.distinct(bucket_id, "source", source["source_id"])
        for metric in ("inputs", "supervised"):
            if metric not in row:
                continue
            value = row[metric]
            if type(value) is not int or value < 0:
                issues.add("invalid_counts")
            else:
                bucket[metric] += value
                bucket[metric + "_rows"] += 1
                stats["tokens"][metric] += value
                stats["tokens"][metric + "_rows"] += 1
                if metric == "supervised" and value == 0:
                    issues.add("zero_supervision")
        if ("inputs" in row and "supervised" in row and "invalid_counts" not in issues
                and row["inputs"] < row["supervised"]):
            issues.add("invalid_counts")
        if source.get("code_language") == "python":
            def unique(kind, value):
                stats["code"]["unique_" + kind] += self.index.distinct(str(ref[1]), kind, raw_hash(value))
            code = pairs[-1][1] if pairs and not selected_text else text
            stats["code"].update(python_stats(code, row, issues, unique))
        blocked, admission_issues = False, set()
        keys = set(_identities(row, text, pairs, paragraphs, self.cfg, task, issues, selected_text=selected_text))
        if alternate_text is not None:
            keys.update({("raw", raw_hash(alternate_text)), ("normalized", normalized_hash(alternate_text))})
        if tail is not None:
            keys.update({("prompt", raw_hash(tail)), ("normalized_prompt", normalized_hash(tail)),
                         ("reward_prompt", reward_question_key(tail).hex())})
            if self.cfg["session_isolation"]:
                keys.add(("compact_prompt", compact_hash(tail)))
        for kind, digest in sorted(keys):
            if kind in ("normalized", "template", "document"):
                bucket["unique_" + kind] += self.index.distinct(bucket_id, kind, digest)
                stats["distinct"][kind] += self.index.distinct(str(ref[1]), kind, digest)
            name = "duplicate_" + kind
            if ref[0] == "train" and name in self.rejected and self.index.accepted_match(kind, digest):
                admission_issues.add(name)
            for prior in self._register(kind, digest, ref, source):
                blocked |= self._match(kind, prior, ref, issues)
                if prior[0] != ref[0]:
                    admission_issues.add(name)
        if ref[0] == "train":
            prompts = [p for p, _ in pairs]
            if selected_text or not prompts:
                prompts.append(text)
            if tail is not None:
                prompts.append(tail)
            if isinstance(row.get("generation_prompt"), str):
                prompts.append(row["generation_prompt"])
            for prompt in prompts:
                if prior := self.index.answer_match(prompt):
                    blocked |= self._match("gold_in_prompt", prior, ref, issues)
        else:
            for _, answer in pairs:
                self.index.add_answer(answer, ref)
            if isinstance(row.get("answer"), str):
                self.index.add_answer(row["answer"], ref)
        for kind, prior, score, accepted in self.index.similar(text, row, ref):
            blocked |= self._match(kind, prior, ref, issues, score)
            if prior[0] != ref[0] or accepted:
                admission_issues.add("duplicate_" + kind)
        return blocked, keys, admission_issues

    def _record(self, item, source, stats, writers):
        stats["rows"] += 1
        issues = set()
        ref = (source["split"], stats["index"], item.position)
        row, text, pairs = _extract(item, source, issues, self.cfg["session_isolation"])
        if not issues & STRUCTURAL:
            layout = ("dialogue_turns" if item.turns is not None else
                      "selected_text" if stats["selected_text_fields"] else "conversation" if pairs else "text")
            stats["layouts"][layout] += 1
        blocked, keys, admission_issues = False, (), set()
        if not issues & STRUCTURAL:
            stats["parsed"] += 1
            turns = item.turns if item.turns is not None else row.get("turns")
            tail = (turns[-1] if layout != "selected_text" and isinstance(turns, (list, tuple))
                    and len(turns) % 2 and isinstance(turns[-1], str) else None)
            messages = row.get("messages")
            if layout == "conversation" and isinstance(messages, list) and messages[-1]["role"] == "user":
                tail = messages[-1]["content"]
            alternate = item.raw if isinstance(item.raw, str) and item.text != item.raw else None
            blocked, keys, admission_issues = self._inspect(
                row, text, pairs, ref, source, stats, issues, selected_text=layout == "selected_text",
                alternate_text=alternate, tail=tail,
            )
        if "empty_text" in issues or "empty_answer" in issues:
            stats["empty"] += 1
        if item.fatal:
            stats["complete"] = False
        if issues & STRUCTURAL:
            stats["malformed"] += 1
        if stats["duplicate_file"]:
            issues.add("duplicate_file")
            admission_issues.add("duplicate_file")
        decisions = issues
        if ref[0] == "train":
            decisions = {issue for issue in issues if not issue.startswith("duplicate_")} | admission_issues
        reject = blocked or bool(self.rejected & decisions)
        if ref[0] == "train" and not reject:
            self.index.accept(keys, ref)
            if self.cfg["policy"] != "report_only":
                try:
                    serialized = _serialized(item.raw)
                except ValueError as error:
                    raise ValueError(f"{source['source_id']}:{item.position}: {error}") from None
        if reject:
            stats["rejected"] += 1
        stats["findings"].update(sorted(issues))
        if issues and len(stats["examples"]) < self.cfg["examples"]:
            stats["examples"].append(dict(position=item.position, issues=sorted(issues)))
        if "findings" in writers:
            # Held-out material never enters a training view or a quarantine payload.
            if issues:
                entry = dict(position=item.position, issues=sorted(issues), rejected=reject,
                             record_sha256=raw_hash(item.raw) if item.raw is not None else None)
                print(json.dumps(entry, sort_keys=True), file=writers["findings"])
            if "accepted" in writers and not reject:
                print(serialized, file=writers["accepted"])
            if "quarantine" in writers and reject:
                # Keep a reproducible origin pointer even for undecodable source bytes.
                print(json.dumps(entry, sort_keys=True), file=writers["quarantine"])

    def scan(self, source, files):
        idx = len(self.sources)
        name = required_text(source["source_id"], "source_id")
        split = source["split"]
        if self.cfg["session_isolation"] and "stage" in source:
            required_text(source["stage"], "stage")
        provenance = {key: source.get(key) for key in PROVENANCE}
        provenance.update(split=split, processing_version=VERSION, filter_policy=self.cfg["policy"],
                          split_policy=self.cfg["task_groups"], reader=source.get("reader", {}))
        reader = provenance["reader"] or {}
        selected = reader.get("record_type") == "text" or any(k in reader for k in ("text_field", "text_columns"))
        fields = text_fields(reader) if files and selected else ()
        required_columns = self.cfg["rules"].get("required_text_columns", ())
        if files and required_columns and (
            reader.get("record_type") == "dialogue_turns"
            or not set(required_columns) <= set(fields or ("text",))
        ):
            raise ValueError("required_text_columns must select columns from structured text fields")
        provenance["selected_text_fields"] = list(fields)
        duplicate_file = False
        if files:
            path = Path(source["path"]).absolute()
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a local, regular file: {path}")
            version, digest = _version(path), sha256_file(path)
            if "sha256" in source and source["sha256"] != digest:
                raise ValueError(f"SHA256 mismatch for {name} ({split}) at {path}")
            if path in self.expected and self.expected[path] != (version, digest):
                raise ValueError(f"Source changed during audit: {path}")
            self.expected[path] = (version, digest)
            provenance.update(source_path=str(path), sha256=digest)
            for prior in self._register("file", digest, (split, idx, 0), source):
                self._match("file", prior, (split, idx, 0), set())
                duplicate_file = True
        elif "path" in source:
            provenance["source_path"] = str(source["path"])
        missing = [k for k in ("dataset_name", "dataset_version", "license", "created_at")
                   if not isinstance(source.get(k), str) or not source[k].strip()]
        if missing:
            self.warnings.append(f"{name}/{split} lacks provenance fields {', '.join(missing)}")
        stats = dict(index=idx, **provenance, rows=0, parsed=0, empty=0, malformed=0, rejected=0, complete=True,
                     duplicate_file=duplicate_file,
                     examples=[], findings=Counter(), code=Counter(), tokens=Counter(), distinct=Counter(),
                     signals=Counter(), long_types=Counter(), tasks=Counter(), layouts=Counter())
        self.sources.append(stats)
        hasher = hashlib.sha256()
        with ExitStack() as stack:
            writers = {}
            if self.output is not None:
                names = ["findings"]
                if split == "train" and self.cfg["policy"] != "report_only":
                    names.append("accepted")
                    if self.cfg["policy"] == "quarantine":
                        names.append("quarantine")
                for key in names:
                    target = self.output / f"{idx:04d}.{key}.jsonl"
                    writers[key] = stack.enter_context(target.open("x", encoding="utf8"))
            for item in _stream(source, files):
                if not files:
                    hasher.update(bytes.fromhex(raw_hash(item.raw)))
                self._record(item, source, stats, writers)
            for stream in writers.values():
                stream.flush()
                os.fsync(stream.fileno())
        if not files:
            stats["rows_sha256"] = hasher.hexdigest()
        stats["eligible"] = stats["rows"] - stats["rejected"]
        stats["accepted"] = stats["eligible"] if split == "train" and "accepted" in writers else 0
        stats["quarantined"] = stats["rejected"] if split == "train" and "quarantine" in writers else 0
        if not stats["complete"] or not stats["rows"] or stats["rejected"]:
            self.blockers.append(f"{name}/{split} rows={stats['rows']}, rejected={stats['rejected']}, "
                                 f"complete={stats['complete']}")
        elif stats["findings"]:
            self.warnings.append(f"{name}/{split} has review findings")
        metrics = stats["signals"]
        stats["scores"] = {
            "deterministic": {
                "nonempty_fraction": _divide(stats["parsed"], stats["parsed"] + stats["empty"]),
                "structural_validity": _divide(stats["rows"] - stats["malformed"], stats["rows"]),
                "unique_content_fraction": _divide(stats["distinct"]["normalized"], stats["parsed"]),
            },
            "statistical": {
                "mean_char_entropy_bits": _divide(metrics["char_entropy_sum"], stats["parsed"]),
                "mean_distinct_char_fraction": _divide(metrics["distinct_char_ratio_sum"], stats["parsed"]),
                "han_fraction": _divide(metrics["han"], metrics["characters"]),
            },
            "unscored": ["readability", "language_correctness", "qa_relevance", "verifiability"],
            "model": None, "human": None,
        }
        if stats["code"]:
            code = stats["code"]
            code["structure_repeat_ratio"] = (1 - code["unique_structures"] / code["valid_programs"]
                                              if code["valid_programs"] else None)
            code["test_presence_ratio"] = _divide(code["with_tests"], code["programs"])

    def report(self):
        for path, (version, digest) in self.expected.items():
            if _version(path) != version or sha256_file(path) != digest or _version(path) != version:
                raise ValueError(f"Source changed during audit: {path}")
        for kind, n in sorted(self.leaks.items()):
            dest = self.blockers if kind in self.block_cross else self.warnings
            dest.append(f"{n} cross-split {kind} match(es)")
        if len({s["split"] for s in self.sources}) < 2:
            self.warnings.append("Single split supplied, cross-split isolation NOT VERIFIED")
        if self.cfg["near_method"] != "prefix":
            self.warnings.append("Near duplicate recall NOT VERIFIED")
        totals = defaultdict(Counter)
        for (split, _), counts in self.origins.items():
            totals[split].update(counts)
        origins = []
        for (split, origin), counts in sorted(self.origins.items()):
            total = totals[split]
            shares = {"rows": _divide(counts["rows"], total["rows"])}
            for key in ("inputs", "supervised"):
                shares[key] = (_divide(counts[key], total[key]) if total[key + "_rows"] == total["rows"]
                               else None)
            origins.append(dict(split=split, origin=origin, counts=counts, shares=shares,
                                unique_ratio=_divide(counts["unique_normalized"], counts["rows"])))
        status = "BLOCKED" if self.blockers else "READY_WITH_WARNINGS" if self.warnings else "READY"
        result = dict(version=VERSION, normalization=NORMALIZATION_VERSION, status=status, options=self.cfg,
                      blockers=self.blockers, warnings=self.warnings, sources=self.sources, origins=origins,
                      leakage=self.leaks, duplicates=self.duplicates, matches=self.examples,
                      near=self.index.near, semantic=self.index.semantic)
        if self.cfg["session_isolation"]:
            exposed = self.index.exposure_counts()
            comparisons = [
                dict(first_stage=a, first_split=b, second_stage=c, second_split=d, identities=counts)
                for (a, b, c, d), counts in sorted(self.stage_matches.items())
            ]
            coverage = []
            for s in self.sources:
                if s["split"] == "train":
                    continue
                hits = exposed.get(s["index"], 0)
                coverage.append(dict(source=s["index"], rows=s["rows"], matched_rows=hits,
                                     fraction=_divide(hits, s["rows"])))
            result["session_isolation"] = dict(version=SESSION_VERSION, stage_matches=comparisons,
                                               held_out_vs_train=coverage)
        return result


def _audit(sources, cfg, files, output):
    specs = [dict(s, split=split_name(s["split"])) for s in sources]
    if not specs:
        raise ValueError("No sources to audit")
    with TemporaryDirectory(prefix="nanochat-quality-") as tmp:
        with closing(sqlite3.connect(Path(tmp) / "audit.sqlite")) as db:
            auditor = _Audit(db, cfg, output)
            # Register held-out material first even if the config lists training first.
            for source in sorted(specs, key=lambda s: s["split"] == "train"):
                with db:
                    auditor.scan(source, files)
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Quality index integrity check failed")
            return auditor.report()


def audit_rows(sources, *, options=None):
    """Audit resolved recipe rows. The caller owns file/manifest/tokenizer binding."""
    cfg = configuration(options)
    if cfg["policy"] != "report_only":
        raise ValueError("Use audit_sources and a fresh output directory to create filtered views")
    return _audit(sources, cfg, False, None)


def audit_sources(sources, *, options=None, output=None, dry_run=False):
    """Audit local files, optionally publishing one immutable report and train-only views."""
    cfg = configuration(options)
    sources = list(sources)
    for index, source in enumerate(sources):
        label = f"sources[{index}]"
        if not isinstance(source, dict):
            raise ValueError(f"{label} must be a mapping")
        validate_file_source(source, label)
    if dry_run:
        result = _audit(sources, cfg, True, None)
        result["export_validation"] = "checked" if cfg["policy"] != "report_only" else "not_requested"
        return result
    if output is None:
        if cfg["policy"] != "report_only":
            raise ValueError("Filtering needs a new output directory")
        return _audit(sources, cfg, True, None)
    target = Path(output).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"), TemporaryDirectory(dir=target.parent) as tmp:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage = Path(tmp) / "audit"
        stage.mkdir()
        report = _audit(sources, cfg, True, stage)
        report["generated_at"] = datetime.now(timezone.utc).isoformat()
        report["artifacts"] = {f.name: sha256_file(f) for f in sorted(stage.iterdir())}
        with (stage / "manifest.json").open("x", encoding="utf8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        stage.rename(target)
        return report
