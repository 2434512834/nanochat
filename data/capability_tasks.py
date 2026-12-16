"""Generate Chinese SFT and free-generation suites with held-out capability tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile


VERSION = "capability-tasks-v1"
SPLITS = ("train", "dev", "test")
COMPOSITIONS = {
    "train": (("extract", "reverse", "add"), ("extract", "add"), ("reverse", "add")),
    "dev": (("extract", "add", "reverse"),),
    "test": (("reverse", "add", "reverse"),),
}
ATOMICS = (("extract",), ("reverse",), ("add",))
UNKNOWN = "资料不足"
MEMORY_TURNS = ("register", "distractor", "update", "current", "previous", "other")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def operation_result(value, operations, increment):
    for operation in operations:
        if operation == "extract":
            value = "".join(character for character in value if "0" <= character <= "9")
        elif operation == "reverse":
            value = value[::-1]
        elif operation == "add":
            value = str(int(value) + increment)
        else:
            raise ValueError(f"Unsupported operation {operation}")
    return value


def composition_group(split, prefix, digits, increment, operations):
    value = f"{prefix}X{digits[0]}Y{digits[1:]}" if "extract" in operations else digits
    instructions = {
        "extract": "保留数字并维持当前顺序",
        "reverse": "将当前字符串逐字符倒序",
        "add": f"将当前字符串作为十进制整数，加上 {increment}",
    }
    steps = "，再".join(instructions[operation] for operation in operations)
    templates = {
        "train": "给定输入 {value}。按顺序执行：{steps}。只输出结果。",
        "dev": "输入为 {value}。请依次{steps}，只写最终值。",
        "test": "处理对象是 {value}。不得交换以下动作的先后：{steps}。仅返回结果。",
    }
    task = "composition_atomic" if len(operations) == 1 else "composition"
    return [(task, [(templates[split].format(value=value, steps=steps),
                     operation_result(value, operations, increment))])]


def memory_group(split, entity, old, new, distractor):
    intro = {
        "train": f"请登记：{entity} 的当前代号为 {old}。只回复已登记。",
        "dev": f"录入资料，{entity} 目前使用 {old}。请回答已登记。",
        "test": f"建一条档案：{entity} 现在的代号是 {old}。确认语只写已登记。",
    }[split]
    return [("memory", [
        (intro, "已登记"),
        (f"另一个对象 {entity}V 使用代号 {distractor}。只回复已登记。", "已登记"),
        (f"更新 {entity} 的代号为 {new}。原代号保留为历史。只回复已更新。", "已更新"),
        (f"{entity} 当前的代号是什么？只写代号。", new),
        (f"{entity} 更新前的代号是什么？只写代号。", old),
        (f"{entity}V 的代号是什么？只写代号。", distractor),
    ])]


def grounding_group(split, entity, original, revised, distractor):
    templates = {
        "train": "依据记录回答。记录：{record}。{question}",
        "dev": "只采用本题给出的资料，不沿用旧答案。资料：{record}。{question}",
        "test": "档案摘录：{record}。请以这份摘录为准。{question}",
    }
    question = f"{entity} 当前使用什么代号？有记录只写代号，无记录只写{UNKNOWN}。"
    alternatives = (
        ("grounding_original", f"{entity} 的代号为 {original}", original),
        ("grounding_revised", f"{entity} 的代号为 {revised}", revised),
        ("grounding_missing", f"{entity}V 的代号为 {distractor}", UNKNOWN),
    )
    return [(task, [(templates[split].format(record=record, question=question), answer)])
            for task, record, answer in alternatives]


def generate_split(split, count, seed):
    if split not in SPLITS or type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("Expected a valid split, positive count and integer seed")
    rng = random.Random(digest([VERSION, split, seed]))
    prefix = {"train": "A", "dev": "G", "test": "N"}[split]
    rows, cases = [], []
    for index in range(count):
        entity = f"{prefix}{index:06d}"
        # Distinct code classes avoid collisions between original, revised and distractor.
        old, new, distractor = [f"{entity}{label}{rng.randrange(100):02d}" for label in "UVZ"]
        # Use a split-distinct numeric residue and unique index for numeric-only prompts.
        digits = f"{index + 1}{SPLITS.index(split) + 1}{rng.randrange(10)}"
        increment = rng.randint(2, 31)
        groups = {
            "composition": composition_group(split, entity, digits, increment,
                                             COMPOSITIONS[split][index % len(COMPOSITIONS[split])]),
            "composition_atomic": composition_group(split, entity, digits, increment,
                                                    ATOMICS[index % len(ATOMICS)]),
            "memory": memory_group(split, entity, old, new, distractor),
            "grounding": grounding_group(split, entity, old, new, distractor),
        }
        for task_family, transcripts in groups.items():
            group_id = digest([VERSION, split, seed, task_family, index])
            for task, turns in transcripts:
                messages = []
                for turn_index, (prompt, answer) in enumerate(turns):
                    messages.append({"role": "user", "content": prompt})
                    case = {
                        "id": f"{group_id}-{task}-{turn_index}",
                        "family_id": group_id, "origin": VERSION,
                        "domain": task, "slice": "unseen",
                        "metric": "exact", "scoring_rule": "literal_v2",
                        "messages": messages.copy(), "answer": answer,
                        "source_hashes": [digest(messages)],
                    }
                    if task_family == "memory":
                        case.update(episode_id=group_id, turn_index=turn_index)
                        case["domain"] = f"memory_{MEMORY_TURNS[turn_index]}"
                    if task_family == "grounding":
                        case["contrast_id"] = group_id
                    cases.append(case)
                    messages.append({"role": "assistant", "content": answer})
                rows.append({
                    "generator_version": VERSION, "split": split, "task": task,
                    "group_id": group_id, "sample_id": digest(messages), "messages": messages,
                    "answer": turns[-1][1],
                })
    return rows, cases


def write_dataset(output_dir, *, train_count=300, dev_count=30, test_count=60, seed=42):
    if type(train_count) is not int or train_count < len(ATOMICS):
        raise ValueError("train-count must cover every atomic operation and training order")
    target = Path(output_dir).resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": train_count, "dev": dev_count, "test": test_count}
    manifest = {"schema_version": 1, "generator_version": VERSION, "seed": seed,
                "groups_per_family": counts, "files": {}, "evaluation": {},
                "operation_orders": COMPOSITIONS}
    with tempfile.TemporaryDirectory(prefix=f".{target.name}.", dir=target.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        previous_hashes = set()
        for split, count in counts.items():
            rows, cases = generate_split(split, count, seed)
            hashes = {case["source_hashes"][0] for case in cases}
            if len(hashes) != len(cases) or hashes & previous_hashes:
                raise ValueError(f"Duplicate prompt within or across splits: {split}")
            previous_hashes.update(hashes)
            for filename, values, section in [(f"{split}.jsonl", rows, "files"),
                                               (f"{split}-eval.jsonl", cases, "evaluation")]:
                if split == "train" and section == "evaluation":
                    continue
                content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                  for row in values).encode("utf-8")
                (stage / filename).write_bytes(content)
                manifest[section][split] = {"rows": len(values), "sha256": hashlib.sha256(content).hexdigest()}
            if split == "train":
                content = "".join(value + "\n" for value in sorted(hashes)).encode("ascii")
                (stage / "train-hashes.txt").write_bytes(content)
                manifest["train_hashes_sha256"] = hashlib.sha256(content).hexdigest()
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
    return manifest


def load_rows(payload, split, manifest):
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    count = manifest["groups_per_family"][split]
    expected, _ = generate_split(split, count, manifest["seed"])
    if rows != expected:
        raise ValueError(f"{split} rows do not match the recorded capability generator and seed")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-count", type=int, default=300)
    parser.add_argument("--dev-count", type=int, default=30)
    parser.add_argument("--test-count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        manifest = write_dataset(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
