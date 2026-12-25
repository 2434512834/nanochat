"""Publish a small Chinese knowledge course for MID/CPT, local SFT and blind evaluation."""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.session_identity import compact_hash
from data.zh_skills.core import dialogue
from data.zh_skills.prompt_io import digest, dump
from eval.near_overlap import scan_near_overlap
from eval.zh_scoring import load_rows
from nanochat.training_routes.admission import parse_training_row, required_text


TOPICS = Path(__file__).with_suffix(".json")
CASES = TOPICS.parent.parent / "eval" / "knowledge_zh.jsonl"
VERSION = "knowledge-zh-v1"
STYLES = ("standard", "plain", "followup")


def _project(catalog, cases):
    """Keep every view of a concept on the same side of the split."""
    if set(catalog) != {"train", "dev"}:
        raise ValueError("Expected exactly train and dev topic lists")
    views, groups, seen = {}, set(), {}

    def register(text, owner):
        key = compact_hash(required_text(text, owner))
        if key in seen:
            raise ValueError(f"Repeated text in {owner} and {seen[key]}")
        seen[key] = owner

    for case in cases:
        if (case["split"] != "test" or case["task"] != "knowledge"
                or case["scoring"] not in ("review", "exact")):
            raise ValueError("Expected held-out knowledge questions")
        groups.add(case["group_id"])
        # Short closed answers may recur. They are never training labels.
        for msg in case["messages"]:
            if msg["role"] == "user" or case["scoring"] == "review":
                register(msg["content"], case["id"])

    for split, suffix in (("train", ""), ("dev", "_val")):
        topics = catalog[split]
        if not isinstance(topics, list) or not topics:
            raise ValueError(f"Empty or invalid {split} topics")
        documents, conversations = [], []
        for topic in topics:
            if not isinstance(topic, dict) or set(topic) != {"id", "text", *STYLES}:
                raise ValueError(f"Invalid {split} topic fields")
            group = required_text(topic["id"], "topic id")
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", group) or group in groups:
                raise ValueError(f"Invalid or duplicate topic id {group}")
            groups.add(group)
            register(topic["text"], group)
            documents.append(dict(text=topic["text"], group_id=group))
            for style in STYLES:
                turns = topic[style]
                if (not isinstance(turns, list) or len(turns) % 2
                        or (len(turns) < 4 if style == "followup" else len(turns) != 2)):
                    raise ValueError(f"Expected complete {style} conversation for {group}")
                sample = f"{group}.{style}"
                for text in turns:
                    register(text, sample)
                conversations.append(dict(sample_id=sample, group_id=group, document_id=group,
                                          split=split, task="knowledge", domain=style,
                                          messages=dialogue(turns)))
        views[f"mid/knowledge{suffix}.jsonl"] = documents
        views[f"sft/{split}.jsonl"] = conversations
    return views


def _mixture(output, count, hashes):
    files = {name: hashes["sft/" + name] for name in ("train.jsonl", "dev.jsonl")}
    source = dict(id="knowledge", kind="jsonl", path=str(output.resolve() / "sft"),
                  origin="SYNTHETIC", dataset_version=VERSION, files=files)
    return dict(field="source_id", seed=42, samples=count, sources=[source], weights={"knowledge": 1},
                allocation=dict(max_repeats=0), source_limits={"knowledge": dict(min_coverage=1)},
                data_quality=dict(session_isolation=True, near_method="prefix", near_threshold=0.85,
                                  block_cross=["near", "reward_prompt", "gold_in_prompt"]))


def publish(output, *, topics=TOPICS, cases=CASES):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as tmp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage = Path(tmp) / "course"
        stage.mkdir()
        raw, suite = topics.read_bytes(), cases.read_bytes()
        (stage / "cases.jsonl").write_bytes(suite)
        questions = load_rows(stage / "cases.jsonl", digest(suite))
        views = _project(parse_training_row(raw), questions)
        hashes = {"cases.jsonl": digest(suite)}
        counts = {"cases.jsonl": len(questions)}
        for name, rows in views.items():
            path = stage / name
            path.parent.mkdir(exist_ok=True)
            payload = "".join(dump(row) + "\n" for row in rows).encode("utf8")
            path.write_bytes(payload)
            hashes[name], counts[name] = digest(payload), len(rows)

        # Compare every user turn, including follow-ups, with earlier splits and MID prose.
        train = [stage / "sft/train.jsonl", stage / "mid/knowledge.jsonl"]
        dev = [stage / "sft/dev.jsonl", stage / "mid/knowledge_val.jsonl"]
        prompts = [dict(id=r["sample_id"], messages=r["messages"]) for r in views["sft/dev.jsonl"]]
        for held_out, sources in ((prompts, train), (questions, train + dev)):
            result = scan_near_overlap(held_out, sources, threshold=0.8, width=4, min_contained_chars=12)
            if result["matches"]:
                raise ValueError(f"Overlapping held-out prompts: {sorted(result['matches'])}")

        spec = _mixture(output, counts["sft/train.jsonl"], hashes)
        payload = (dump(spec) + "\n").encode("utf8")
        (stage / "mixture.json").write_bytes(payload)
        hashes["mixture.json"] = digest(payload)
        manifest = dict(version=VERSION, topics_sha256=digest(raw), counts=counts, files=hashes)
        (stage / "manifest.json").write_text(dump(manifest) + "\n", encoding="utf8")
        if topics.read_bytes() != raw or cases.read_bytes() != suite:
            raise ValueError("Knowledge sources changed during publication")
        stage.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--topics", type=Path, default=TOPICS)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(dump(publish(args.output_dir, topics=args.topics, cases=args.cases)))


if __name__ == "__main__":
    main()
