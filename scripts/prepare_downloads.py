"""Inspect verified raw files and emit candidate views. No training or automatic data mixing."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import tempfile

from filelock import FileLock
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data.parquet.quality import sha256_file
from nanochat.training_routes.admission import parse_training_row
from scripts.fetch_training_corpora import PROFILES, validate, verify

TINY_CATEGORIES = {"中文文章": "zh_education", "英文网页": "web_en", "数学": "math", "代码": "code",
                   "百科": "encyclopedia", "古文和公版书": "classics", "论文": "papers", "合成": "synthetic",
                   "英文书": "books_en", "法律": "law"}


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


def _jsonl(path, dest):
    kind = {"dpo.jsonl": "dpo", "sft_t2t_mini.jsonl": "sft", "sft_t2t.jsonl": "sft",
            "COIG-CQIA-full.jsonl": "coig"}.get(path.name)
    stats = Counter()
    with ExitStack() as stack:
        files = {}
        stream = stack.enter_context(path.open("rb"))
        for number, raw in enumerate(stream, 1):
            row = parse_training_row(raw)
            if kind:
                category, record = adapt(row, kind)
                name = f"{kind}_{category}.jsonl" if record else f"{kind}_review.jsonl"
                if name not in files:
                    files[name] = stack.enter_context((dest / name).open("x", encoding="utf8"))
                payload = record if record else {"reason": category}
                payload["source_line"] = number
                files[name].write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            elif path.name in ("agent_rl.jsonl", "agent_rl_math.jsonl", "rlaif.jsonl"):
                category = "agent" if isinstance(row.get("conversations"), list) and "gt" in row else "review"
            else:
                text = row.get("completion" if path.name.startswith("wikipedia") else "text")
                category = "text" if isinstance(text, str) and text.strip() else "review"
            stats[category] += 1
    return stats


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
                counts = _jsonl(path, dest)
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
    args = parser.parse_args()
    build(args.root, args.output, args.profile)
