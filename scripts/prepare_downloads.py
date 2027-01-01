"""Inspect verified raw files and emit candidate views. No training or automatic data mixing."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from filelock import FileLock
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data.minimind_prompt_protection import load_protected_prompts, protected_prompt_hits
from data.parquet.quality import sha256_file
from nanochat.training_ops.quality_rules import invalid_value
from nanochat.training_routes.admission import SplitGuard, parse_training_row, preference_prompt, read_jsonl_snapshot
from scripts.fetch_training_corpora import PINS, PROFILES, SIZES, validate, verify

TINY_CATEGORIES = {"中文文章": "zh_education", "英文网页": "web_en", "数学": "math", "代码": "code",
                   "百科": "encyclopedia", "古文和公版书": "classics", "论文": "papers", "合成": "synthetic",
                   "英文书": "books_en", "法律": "law"}
RLAIF_SOURCE = "rlaif.jsonl"
RLAIF_SPLIT_PROTOCOL = "minimind-rlaif-prompt-split-v1"
RLAIF_PROTECTION_PROTOCOL = "minimind-rlaif-external-prompts-v1"
RLAIF_FILES = {"rlaif_candidates.jsonl", "rlaif_review.jsonl", "rlaif_train_prompts.jsonl", "rlaif_dev_prompts.jsonl"}
RLAIF_EXCLUDED = "rlaif_excluded.jsonl"


def _tiny(path, dest):
    """Partition the original rows once, preserving source, category, license and quality."""
    stats, writers = Counter(), {}
    with ExitStack() as stack:
        pf = stack.enter_context(pq.ParquetFile(path))
        if not {"text", "category", "quality", "source", "license"} <= set(pf.schema_arrow.names):
            raise ValueError("unexpected TinyBrain schema")
        for batch in pf.iter_batches(batch_size=2048):
            cats = batch.column("category")
            for name in pc.unique(cats).to_pylist():
                slug = TINY_CATEGORIES[name]
                rows = batch.filter(pc.equal(cats, name))
                if slug == "zh_education" and not set(rows.column("source").to_pylist()) <= {"fw22_4_5", "fw22_3_4"}:
                    raise ValueError("unrecognized education source")
                if slug not in writers:
                    writers[slug] = stack.enter_context(pq.ParquetWriter(dest / f"{slug}.parquet",
                                                                         batch.schema, compression="zstd"))
                writers[slug].write_batch(rows)
                stats[name] += len(rows)
        if sum(stats.values()) != pf.metadata.num_rows or not stats["中文文章"]:
            raise ValueError("incomplete TinyBrain partitions")
    for name, count in stats.items():
        if pq.read_metadata(dest / f"{TINY_CATEGORIES[name]}.parquet").num_rows != count:
            raise ValueError("partition row mismatch")
    return stats


def _plain(turns):
    if not isinstance(turns, list) or not turns:
        return False
    i = 0
    for message in turns:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            return False
        if not isinstance(message["content"], str) or not message["content"].strip():
            return False
        if i == 0 and message["role"] == "system":
            continue
        if message["role"] != ("assistant" if i % 2 else "user"):
            return False
        i += 1
    return i > 0 and not i % 2


def _rlaif(row):
    if set(row) != {"conversations"} or invalid_value(row):
        return "unsupported_rollout_record", None
    turns = row["conversations"]
    if (not isinstance(turns, list) or len(turns) < 2
            or turns[-1] != {"role": "assistant", "content": ""}):
        return "invalid_rollout_placeholder", None
    try:
        prompt = preference_prompt(turns[:-1])
    except ValueError:
        return "invalid_rollout_turns", None
    return "rlaif", {"protocol": "minimind-rlaif-candidate-v1", "messages": prompt}


def adapt(row, kind):
    """Unsupported fields are never silently discarded. Keep their source line for review."""
    if kind == "dpo":
        yes, no = row.get("chosen"), row.get("rejected")
        if set(row) != {"chosen", "rejected"} or not _plain(yes) or not _plain(no):
            return "unsupported_pair", None
        if yes[:-1] != no[:-1]:
            return "different_prompt", None
        if yes[-1]["content"].strip() == no[-1]["content"].strip():
            return "equal_reply", None
        return "preference", dict(prompt=yes[:-1], chosen=yes[-1]["content"], rejected=no[-1]["content"])
    if kind == "coig":
        prompt, context, answer = (row.get(k) for k in ("instruction", "input", "output"))
        if not all(isinstance(v, str) for v in (prompt, context, answer)) or not prompt.strip() or not answer.strip():
            return "unsupported_qa", None
        user = prompt + ("\n" + context if context.strip() else "")
        return "instruction", dict(messages=[dict(role="user", content=user), dict(role="assistant", content=answer)])
    if kind == "rlaif":
        return _rlaif(row)
    if kind != "sft":
        raise ValueError("unknown adapter")
    turns = row.get("conversations")
    # MiniMind also adds a literal empty placeholder to ordinary user/assistant turns.
    # Never strip whitespace, null, tool fields, or nonempty reasoning.
    if isinstance(turns, list):
        turns = [{k: v for k, v in message.items() if k != "reasoning_content"}
                 if isinstance(message, dict) and message.get("reasoning_content") == ""
                 else message for message in turns]
    if set(row) != {"conversations"} or not _plain(turns) or any(
        message["role"] == "assistant" and "<tool_call>" in message["content"] for message in turns
    ):
        keys = set(row)
        if isinstance(turns, list):
            for message in turns:
                if isinstance(message, dict):
                    keys.update(message)
        if keys.intersection({"tool_calls", "tools", "function_call", "tool_call_id"}) or (
            isinstance(turns, list) and any(
                isinstance(message, dict) and (
                    message.get("role") in ("tool", "function", "observation")
                    or (message.get("role") == "assistant" and isinstance(message.get("content"), str)
                        and "<tool_call>" in message["content"])
                )
                for message in turns
            )
        ):
            return "tools", None
        return ("reasoning" if "reasoning_content" in keys else "other_schema"), None
    label = "multi_turn" if sum(m["role"] == "assistant" for m in turns) > 1 else "single_turn"
    return label, dict(messages=turns)


def _write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _jsonl(path, dest, *, expected_sha256=None, protected_prompts=None):
    kind = {"dpo.jsonl": "dpo", "sft_t2t_mini.jsonl": "sft", "sft_t2t.jsonl": "sft",
            "COIG-CQIA-full.jsonl": "coig", RLAIF_SOURCE: "rlaif"}.get(path.name)
    stats = Counter()
    digest = sha256() if expected_sha256 is not None else None
    with ExitStack() as stack:
        files = {}
        excluded = None
        if protected_prompts:
            if kind != "rlaif" or expected_sha256 is None:
                raise ValueError("Prompt protection requires a fixed RLAIF input")
            excluded = stack.enter_context((dest / RLAIF_EXCLUDED).open("x", encoding="utf8"))
        stream = stack.enter_context(path.open("rb"))
        for number, raw in enumerate(stream, 1):
            if digest is not None:
                digest.update(raw)
            row = parse_training_row(raw)
            if kind:
                category, record = adapt(row, kind)
                if (excluded is not None and record
                        and (matches := protected_prompt_hits(record["messages"], protected_prompts))):
                    _write_row(excluded, {"source_line": number, "sample_id": _rlaif_sample_id(expected_sha256, number),
                                          "matches": matches})
                    stats["protected_prompt"] += 1
                    continue
                label = "candidates" if kind == "rlaif" else category
                name = f"{kind}_{label}.jsonl" if record else f"{kind}_review.jsonl"
                if name not in files:
                    files[name] = stack.enter_context((dest / name).open("x", encoding="utf8"))
                payload = record if record else {"reason": category}
                payload["source_line"] = number
                _write_row(files[name], payload)
            elif path.name in ("agent_rl.jsonl", "agent_rl_math.jsonl"):
                category = "agent" if isinstance(row.get("conversations"), list) and "gt" in row else "review"
            else:
                text = row.get("completion" if path.name.startswith("wikipedia") else "text")
                category = "text" if isinstance(text, str) and text.strip() else "review"
            stats[category] += 1
    if digest is not None and digest.hexdigest() != expected_sha256:
        raise ValueError(f"Source changed while reading {path}")
    return stats


def _rlaif_groups(rows):
    """Group transitively linked histories by the production prompt identities."""
    guard = SplitGuard("dpo", reward=True, session_isolation=True)
    parents = list(range(len(rows)))
    owners = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, row in enumerate(rows):
        keys = guard.check({"prompt": preference_prompt(row["messages"])}, True)
        for key in keys:
            left, right = root(index), root(owners.setdefault(key, index))
            parents[max(left, right)] = min(left, right)
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    return groups


def _write_rlaif_splits(dest, source_sha256):
    candidate_file = dest / "rlaif_candidates.jsonl"
    if not candidate_file.is_file():
        raise ValueError("No valid RLAIF rollout candidates")
    review_file = dest / "rlaif_review.jsonl"
    if not review_file.exists():
        with review_file.open("x", encoding="utf8"):
            pass
    with candidate_file.open("rb") as stream:
        rows = [parse_training_row(raw) for raw in stream]
    groups = _rlaif_groups(rows)
    goal = max(1, len(rows) // 20)
    remaining, dev = goal, set()

    def order(index):
        source_line = rows[index]["source_line"]
        return sha256(f"{RLAIF_SPLIT_PROTOCOL}:{source_sha256}:{source_line}".encode()).digest()

    for index in sorted(groups, key=order):
        group = groups[index]
        if len(group) <= remaining:
            dev.update(group)
            remaining -= len(group)
        if not remaining:
            break
    if not dev or len(dev) == len(rows):
        raise ValueError("Could not make nonempty disjoint RLAIF Train and Dev splits")

    def output_row(index, split):
        row = rows[index]
        line = row["source_line"]
        return {"prompt": row["messages"], "split": split, "source_line": line,
                "sample_id": _rlaif_sample_id(source_sha256, line)}

    guard = SplitGuard("dpo", reward=True, session_isolation=True)
    with (dest / "rlaif_dev_prompts.jsonl").open("x", encoding="utf8") as stream:
        for index in sorted(dev):
            row = output_row(index, "dev")
            guard.check(row, True)
            _write_row(stream, row)
    with (dest / "rlaif_train_prompts.jsonl").open("x", encoding="utf8") as stream:
        for index in range(len(rows)):
            if index not in dev:
                row = output_row(index, "train")
                guard.check(row, False)
                _write_row(stream, row)
    return {"protocol": RLAIF_SPLIT_PROTOCOL, "status": "PASS", "train_rows": len(rows) - len(dev),
            "dev_rows": len(dev), "dev_target": goal, "group_count": len(groups),
            "largest_group": max(map(len, groups.values())), "strategy": "hold out whole prompt identity groups"}


def _rlaif_sample_id(source_sha256, line):
    return f"minimind-rlaif:{source_sha256}:{line}"


def _protection_receipt(sources, excluded_rows):
    return {"protocol": RLAIF_PROTECTION_PROTOCOL, "status": "PASS",
            "excluded_rows": excluded_rows, "sources": sources}


def build_rollout_candidates(source, output, *, protect_sft_val=None, protect_questions=None):
    """Publish candidate prompts and an independently hashable Train/Dev view from pinned RLAIF bytes."""
    source, output = Path(source).absolute(), Path(output).absolute()
    if (source.name != RLAIF_SOURCE or source.resolve() != source or not source.is_file()
            or source.stat().st_size != SIZES[RLAIF_SOURCE]):
        raise ValueError("Expected the pinned MiniMind RLAIF JSONL file")
    source_sha256 = PINS[RLAIF_SOURCE]
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0), tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        dest = Path(tmp) / "views"
        dest.mkdir()
        protection_sources, protected = load_protected_prompts(sft_val=protect_sft_val, questions=protect_questions)
        counts = _jsonl(source, dest, expected_sha256=source_sha256, protected_prompts=protected)
        split = _write_rlaif_splits(dest, source_sha256)
        report = {"source": RLAIF_SOURCE, "source_sha256": source_sha256, "counts": dict(counts),
                  "split": split, "training_ready": False,
                  "outputs": {file.name: sha256_file(file) for file in sorted(dest.iterdir())}}
        if protection_sources:
            report["protection"] = _protection_receipt(protection_sources, counts["protected_prompt"])
        (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        dest.rename(output)
    return report


def verify_prepared_rlaif(output, source_sha256, *, protect_sft_val=None, protect_questions=None):
    """Validate a cached proposal, including any explicitly bound prompt protection."""
    output = Path(output).absolute()
    receipt = output / "report.json"
    if receipt.resolve() != receipt or not receipt.is_file():
        raise ValueError("Missing or indirect RLAIF proposal receipt")
    report = parse_training_row(receipt.read_bytes())
    split, files, counts = report.get("split"), report.get("outputs"), report.get("counts")
    protection_sources, protected = load_protected_prompts(sft_val=protect_sft_val, questions=protect_questions)
    if ("protection" in report) != bool(protection_sources):
        raise ValueError("RLAIF proposal protection inputs do not match the receipt")
    expected_files = RLAIF_FILES | ({RLAIF_EXCLUDED} if protected else set())
    if (report.get("source") != RLAIF_SOURCE or report.get("source_sha256") != source_sha256
            or source_sha256 != PINS[RLAIF_SOURCE] or report.get("training_ready") is not False
            or not isinstance(split, dict) or split.get("protocol") != RLAIF_SPLIT_PROTOCOL
            or split.get("status") != "PASS" or not isinstance(files, dict) or set(files) != expected_files
            or not isinstance(counts, dict) or type(counts.get("rlaif")) is not int
            or any(type(count) is not int or count <= 0 for count in counts.values())):
        raise ValueError("Invalid RLAIF proposal receipt")
    if protected and report["protection"] != _protection_receipt(protection_sources, counts.get("protected_prompt", 0)):
        raise ValueError("RLAIF proposal protection sources or counts differ from the receipt")
    sizes = [split.get(key) for key in ("train_rows", "dev_rows")]
    if any(type(n) is not int or n <= 0 for n in sizes) or sum(sizes) != counts["rlaif"]:
        raise ValueError("Invalid RLAIF split row counts")
    records = {}
    for name, digest in files.items():
        path = output / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing, indirect or mismatched RLAIF proposal artifact {name}")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Missing, indirect or mismatched RLAIF proposal artifact {name}")
        records[name] = list(read_jsonl_snapshot(raw, path))

    original = {}
    for row in records["rlaif_candidates.jsonl"]:
        line = row.get("source_line")
        if (set(row) != {"protocol", "messages", "source_line"} or row["protocol"] != "minimind-rlaif-candidate-v1"
                or type(line) is not int or line < 1 or line in original):
            raise ValueError("Invalid RLAIF candidate identity")
        prompt = preference_prompt(row["messages"])
        if protected_prompt_hits(prompt, protected):
            raise ValueError("A protected prompt is still present in the RLAIF candidates")
        original[line] = prompt
    review_counts, reviewed_lines = Counter(), set()
    for row in records["rlaif_review.jsonl"]:
        line, reason = row.get("source_line"), row.get("reason")
        if (set(row) != {"reason", "source_line"} or not isinstance(reason, str)
                or reason in ("", "rlaif", "protected_prompt")
                or type(line) is not int or line < 1 or line in original or line in reviewed_lines):
            raise ValueError("Invalid RLAIF review identity")
        reviewed_lines.add(line)
        review_counts[reason] += 1
    excluded_lines = set()
    for row in records.get(RLAIF_EXCLUDED, ()):
        line, matches = row.get("source_line"), row.get("matches")
        if (set(row) != {"matches", "sample_id", "source_line"} or type(line) is not int or line < 1
                or line in original or line in reviewed_lines or line in excluded_lines
                or row["sample_id"] != _rlaif_sample_id(source_sha256, line)
                or not isinstance(matches, dict) or not matches):
            raise ValueError("Invalid protected RLAIF sample identity")
        for name, identities in matches.items():
            if (name not in protected or not isinstance(identities, list) or not identities
                    or any(not isinstance(key, str) or key not in protected[name] for key in identities)
                    or identities != sorted(set(identities))):
                raise ValueError("RLAIF exclusion evidence differs from the protection corpus")
        excluded_lines.add(line)
    if excluded_lines:
        review_counts["protected_prompt"] = len(excluded_lines)
    last_source_line = max((*original, *reviewed_lines, *excluded_lines), default=0)
    source_rows = len(original) + len(reviewed_lines) + len(excluded_lines)
    if dict(review_counts, rlaif=len(original)) != counts or last_source_line != source_rows:
        raise ValueError("RLAIF proposal counts do not account for the source lines")

    guard = SplitGuard("dpo", reward=True, session_isolation=True)
    remaining = original.copy()
    for role in ("dev", "train"):
        rows = records[f"rlaif_{role}_prompts.jsonl"]
        if len(rows) != split[f"{role}_rows"]:
            raise ValueError("Invalid RLAIF split row counts")
        for row in rows:
            line = row.get("source_line")
            if (set(row) != {"prompt", "split", "source_line", "sample_id"}
                    or row["split"] != role or type(line) is not int or line not in remaining
                    or row["sample_id"] != _rlaif_sample_id(source_sha256, line)
                    or row["prompt"] != remaining[line]):
                raise ValueError("RLAIF split prompt differs from its source row")
            guard.check(row, role == "dev")
            del remaining[line]
    return report


def build(root, output, profile="legacy"):
    root, output = Path(root).resolve(), Path(output).absolute()
    source = root / "sources.json"
    digest = sha256_file(source)
    jobs = json.loads(source.read_bytes())
    validate(root, jobs, profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0), tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        dest = Path(tmp) / "views"
        tiny = dest / "tinybrain"
        tiny.mkdir(parents=True)
        report = {"sources_sha256": digest, "inputs": {}, "outputs": {}}
        for job in jobs:
            path = root / job["relative"]
            verify(path, job)
            if path.suffix == ".parquet":
                counts = _tiny(path, tiny)
            elif path.suffix == ".jsonl":
                counts = _jsonl(path, dest, expected_sha256=job["sha256"])
                if path.name == RLAIF_SOURCE:
                    report["rlaif_candidate_split"] = _write_rlaif_splits(dest, job["sha256"])
            else:
                obj = json.loads(path.read_bytes())
                if path.name.startswith("kb_") and isinstance(obj, dict):
                    counts = {"knowledge_entities": len(obj)}
                elif isinstance(obj, list) and all(isinstance(r.get("messages"), list) for r in obj):
                    counts = {"dialogues": len(obj)}
                else:
                    raise ValueError("unexpected KDConv layout")
            if not sum(counts.values()):
                raise ValueError(f"empty input: {job['relative']}")
            report["inputs"][job["relative"]] = dict(counts)
            print(job["relative"], counts, flush=True)
        if sha256_file(source) != digest:
            raise ValueError("inventory changed")
        with (dest / "inventory.csv").open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["原始文件", "来源", "字节数", "记录或实体数", "SHA256"])
            for job in jobs:
                writer.writerow([job["relative"], job["repo"], job["size"],
                                 sum(report["inputs"][job["relative"]].values()), job["sha256"]])
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                report["outputs"][path.relative_to(dest).as_posix()] = sha256_file(path)
        (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="legacy")
    parser.add_argument("--rollout-only", action="store_true",
                        help="treat root as the pinned RLAIF JSONL source and export prompt candidates")
    parser.add_argument("--protect-sft-val", type=Path, help="exclude user prompts in the structured MiniMind SFT Val split")
    parser.add_argument("--protect-questions", type=Path, help="exclude a held-out JSONL inventory of questions")
    args = parser.parse_args()
    if args.rollout_only:
        print(json.dumps(build_rollout_candidates(args.root, args.output, protect_sft_val=args.protect_sft_val,
                                                  protect_questions=args.protect_questions), ensure_ascii=False))
    else:
        if args.protect_sft_val is not None or args.protect_questions is not None:
            parser.error("prompt protection is only available with --rollout-only")
        build(args.root, args.output, args.profile)
