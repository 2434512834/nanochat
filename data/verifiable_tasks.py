"""Deterministic, split-isolated small tasks with programmatic answers.

Usage: python -m data.verifiable_tasks --output-dir /path/to/new-dataset
The JSONL files contain SFT messages plus the structured source and answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path


VERSION = "verifiable-tasks-v1"
SPLITS = ("train", "dev", "test")
TASKS = ("copy", "extract", "add_3digit")
ALPHABETS = {"train": "ABCDEF", "dev": "GHIJ", "test": "KLMN"}
NUMBER_RANGES = {"train": (100, 699), "dev": (700, 799), "test": (800, 999)}
TEMPLATES = {
    "copy": {
        "train": ("请原样复制方括号内的内容：[{}]", "复制目标：{}。只输出目标。"),
        "dev": ("方括号里是什么？[{}] 请逐字输出。",),
        "test": ("读取标记 <{}>，只回复标记中的字符。",),
    },
    "extract": {
        "train": ("字段甲={}；字段乙={}。请只输出字段乙的值。", "记录：甲={}，乙={}。提取乙。"),
        "dev": ("从 甲={} / 乙={} 中摘出乙字段。",),
        "test": ("给定 {{\"甲\":\"{}\",\"乙\":\"{}\"}}，仅回复乙。",),
    },
    "add_3digit": {
        "train": ("计算 {} + {}，只输出十进制整数。", "三个数字的加法：{} 加 {} 等于多少？"),
        "dev": ("请算出 {} 与 {} 的和，只写结果。",),
        "test": ("求整数 {} 加上 {} 后的值。",),
    },
}


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def answer_for(task: str, operands: list[str | int]) -> str:
    if task == "copy":
        return str(operands[0])
    if task == "extract":
        return str(operands[1])
    if task == "add_3digit":
        a, b = operands
        if type(a) is not int or type(b) is not int or not (100 <= a <= 999 and 100 <= b <= 999):
            raise ValueError("add_3digit requires two three-digit integers")
        return str(a + b)
    raise ValueError(f"unknown task: {task}")


def generate_split(split: str, task: str, count: int, seed: int) -> list[dict]:
    if split not in SPLITS or task not in TASKS:
        raise ValueError("unknown split or task")
    if type(count) is not int or count < 0 or type(seed) is not int:
        raise ValueError("count must be nonnegative and seed must be an integer")
    rng = random.Random(_digest([VERSION, split, task, seed]))
    alphabet = ALPHABETS[split]
    templates = TEMPLATES[task][split]
    rows = []
    seen_operands = set()
    if task == "add_3digit":
        lower, upper = NUMBER_RANGES[split]
        capacity = (upper - lower + 1) ** 2
        if count > capacity:
            raise ValueError(f"{split} {task} count exceeds unique operand pairs")
    for index in range(count):
        if task == "add_3digit":
            while True:
                operands = [rng.randint(lower, upper), rng.randint(lower, upper)]
                key = tuple(operands)
                if key not in seen_operands:
                    break
        else:
            # The split-specific alphabet and monotonic index keep entities disjoint.
            def entity(salt: str) -> str:
                return rng.choice(alphabet) + f"{index:06d}" + salt + "".join(rng.choices(alphabet, k=3))
            operands = [entity("X")]
            if task == "extract":
                operands.append(entity("Y"))
            key = tuple(operands)
        seen_operands.add(key)
        template_index = index % len(templates)
        family = f"{task}:{split}:{template_index}"
        answer = answer_for(task, operands)
        prompt = templates[template_index].format(*operands)
        record = {
            "schema_version": 1, "generator_version": VERSION, "seed": seed,
            "split": split, "task": task, "template_family": family,
            "group_id": _digest([task, operands]), "operands": operands,
            "prompt": prompt, "answer": answer,
            "difficulty": "three_digit" if task == "add_3digit" else "exact_string",
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        }
        record["sample_id"] = _digest(record)
        rows.append(record)
    return rows


def write_dataset(output_dir: str | Path, *, train_per_task: int = 1000,
                  dev_per_task: int = 100, test_per_task: int = 100, seed: int = 42) -> dict:
    counts = {"train": train_per_task, "dev": dev_per_task, "test": test_per_task}
    if any(type(count) is not int or count < 0 for count in counts.values()):
        raise ValueError("split counts must be nonnegative integers")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    target = Path(output_dir).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        identities = {split: set() for split in SPLITS}
        families = {split: set() for split in SPLITS}
        files = {}
        for split in SPLITS:
            rows = [row for task in TASKS for row in generate_split(split, task, counts[split], seed)]
            path = stage / f"{split}.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for row in rows:
                    if row["answer"] != answer_for(row["task"], row["operands"]):
                        raise AssertionError("answer verification failed")
                    identities[split].add(row["group_id"])
                    families[split].add(row["template_family"])
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            files[split] = {"rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for index, left in enumerate(SPLITS):
            for right in SPLITS[index + 1:]:
                if identities[left] & identities[right] or families[left] & families[right]:
                    raise AssertionError("cross-split entity or template leakage")
        manifest = {"schema_version": 1, "generator_version": VERSION, "seed": seed,
                    "counts_per_task": counts, "files": files, "split_group_disjoint": True,
                    "split_template_family_disjoint": True}
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if target.exists():
            raise FileExistsError(target)
        os.rename(stage, target)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return manifest


def load_split(dataset_dir: str | Path, split: str, *, for_training: bool = False) -> list[dict]:
    """Read a bound task split; callers must opt into train-only usage."""
    if split not in SPLITS or (for_training and split != "train"):
        raise ValueError("training may only read the train split")
    return _load_splits(dataset_dir, (split,))[split]


def load_sft_splits(dataset_dir, *, include_test=False):
    """Verify all files once per phase. Only train is eligible for optimization."""
    return _load_splits(dataset_dir, ("train", "dev", "test") if include_test else ("train", "dev"))


def _load_splits(dataset_dir, requested):
    from nanochat.chat_protocol import UnsupportedChatFieldError, validate_chat_fields
    from nanochat.training_routes.admission import parse_training_row
    from data.capability_tasks import VERSION as CAPABILITY_VERSION, load_rows as load_capability_rows

    directory = Path(dataset_dir).resolve()
    manifest = parse_training_row((directory / "manifest.json").read_text(encoding="utf-8"))
    version = manifest.get("generator_version")
    if version not in (VERSION, CAPABILITY_VERSION) or set(manifest.get("files", {})) != set(SPLITS):
        raise ValueError("invalid or unsupported verifiable task manifest")
    result = {}
    for name in SPLITS:
        path = directory / f"{name}.jsonl"
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["files"][name]["sha256"]:
            raise ValueError(f"verifiable task split hash mismatch: {name}")
        if name in requested:
            rows = (load_capability_rows(payload, name, manifest) if version == CAPABILITY_VERSION
                    else [parse_training_row(line) for line in payload.decode("utf-8").splitlines()])
            if len(rows) != manifest["files"][name]["rows"]:
                raise ValueError("verifiable task split row count mismatch")
            for row in rows:
                if version == VERSION and (
                    row.get("split") != name or row.get("generator_version") != VERSION
                    or row.get("answer") != answer_for(row["task"], row["operands"])
                ):
                    raise ValueError("verifiable task row identity or answer mismatch")
                try:
                    validate_chat_fields(row)
                except UnsupportedChatFieldError as error:
                    raise ValueError(f"{name} sample_id={row.get('sample_id')}: {error}") from error
            result[name] = rows
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-per-task", type=int, default=1000)
    parser.add_argument("--dev-per-task", type=int, default=100)
    parser.add_argument("--test-per-task", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        manifest = write_dataset(args.output_dir, train_per_task=args.train_per_task,
                                 dev_per_task=args.dev_per_task, test_per_task=args.test_per_task,
                                 seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
