"""Chinese factorial transfer probes and native SFT views. Never feed labels into prompts."""

import random
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from data import knowledge_zh
from data.capability_tasks import digest, operation_result
from nanochat.training_routes.admission import read_jsonl_snapshot, reward_question_key

from .core import dialogue
from .prompt_io import digest as sha256
from .prompt_io import dump
from .publish import encode
from .specialists import generate_specialists

VERSION = "zh-crossed-v1"
AXES = ("wording", "content", "length")
PROGRAMS = {
    "copy": ("原样抄写", "逐字符复制"),
    "reverse": ("逐字符倒序", "从末尾向开头依次写出"),
    "extract": ("按原顺序提取所有数字", "只留下数字，保持排列次序"),
    "add": ("按十进制整数加{n}", "把当前值读作十进制整数并增加{n}"),
}
SEEN_ORDER = ("extract", "reverse", "add")
HELD_ORDER = ("extract", "add", "reverse")


def trace(value, operations, increment):
    """Return each intermediate string. Leading zeroes survive until arithmetic."""
    states = []
    for op in operations:
        value = operation_result(value, (op,), increment)
        states.append(value)
    return states


def _examples(value, increment, split, axes, pair):
    wording = axes[0]
    group = digest([VERSION, value])
    programs = [("copy",), ("reverse",), SEEN_ORDER]
    if split == "test":
        programs.append(HELD_ORDER)
    for ops in programs:
        steps = [PROGRAMS[op][wording].format(n=increment) for op in ops]
        if len(ops) == 1:
            command = steps[0] + "，只输出结果。"
            answer = (
                value if ops == ("copy",) else operation_result(value, ops, increment)
            )
            task, skill = "instruction", ops[0]
        else:
            command = (
                "，再".join(steps)
                + "。仅输出JSON对象，steps为各步结果的字符串数组，answer为最终字符串。"
            )
            states = trace(value, ops, increment)
            answer = dump({"steps": states, "answer": states[-1]})
            task, skill = "process", "seen" if ops == SEEN_ORDER else "held"
        prompt = (
            ("请按以下指令操作。" if not wording else "对最后一行执行这些要求。")
            + command
            + "\n"
            + value
        )
        yield {
            "id": digest([group, prompt]),
            "group_id": group,
            "split": split,
            "task": task,
            "skill": skill,
            "difficulty": len(ops),
            "source": value,
            "operations": list(ops),
            "increment": increment,
            "messages": dialogue((prompt, answer)),
            "pair": pair,
            "axes": dict(zip(AXES, axes, strict=True)),
            "scoring": "exact",
        }


def crossed_rows(seed, split, count):
    """Match the underlying digits across content/wording variants, hold out length and order."""
    if (
        type(seed) is not int
        or type(count) is not int
        or not 1 <= count <= 10000
        or split not in ("train", "dev", "test")
    ):
        raise ValueError("Expected integer seed, 1..10000 groups, and train/dev/test")
    # Interleave train/dev/test in a common permutation. Neither end of the digit
    # string exposes the split, and increasing the sample budget preserves prefixes.
    pool = random.Random(digest([VERSION, seed])).sample(range(100000), 30000)
    offset = ("train", "dev", "test").index(split)
    for index in range(count):
        pair = digest([VERSION, seed, split, index])
        rng = random.Random(pair)
        digits = f"{pool[3 * index + offset]:05}"
        increment = rng.randint(1, 99)
        positions = rng.choices(range(12), k=12)
        for content, length in (
            product(range(2), repeat=2) if split == "test" else [(0, 0)]
        ):
            markers = "江海松竹石林星火山河雾雨" if content else "ABCDEFGHIJKL"
            body = "".join(markers[i] for i in positions)
            value = body[0] + digits[:2] + body[1] + digits[2:] + body[2]
            if length:
                value += body[3:] + digits + body[-1]
            for wording in range(2) if split == "test" else (0,):
                yield from _examples(
                    value, increment, split, (wording, content, length), pair
                )


def _collect(path, seed, count):
    knowledge = knowledge_zh.publish(path)
    seen, groups, prompts = set(), {}, set()
    splits = {}
    for split in ("train", "dev", "test"):
        # Native SFT normally requires eight distinct development examples per task.
        n = {"train": count, "dev": max(8, count // 4), "test": max(1, count // 4)}[
            split
        ]
        rows = list(crossed_rows(seed, split, n))
        options = {
            "style": {"language_control": {"conditional_embedding": True}},
            "math": {
                "output_format": "direct" if split == "test" else ("steps", "direct")
            },
            "code": {},
        }
        for task, extra in options.items():
            for cluster in generate_specialists(
                seed=seed,
                sample_count=n,
                task_family=task,
                split=split,
                _seen=seen,
                **extra,
            ):
                rows.extend(cluster)
        key = "cases.jsonl" if split == "test" else f"sft/{split}.jsonl"
        raw = (path / key).read_bytes()
        if sha256(raw) != knowledge["files"][key]:
            raise ValueError("Knowledge input changed")
        for row in read_jsonl_snapshot(raw, key):
            if split != "test":
                row.update(id=row["sample_id"], skill=row["domain"], difficulty=1)
            elif row["scoring"] != "exact":
                continue  # The original open-ended review cases require human evaluation.
            rows.append(row)
        if split == "dev":
            # Two independent closed development topics complement the six knowledge chats.
            rng = random.Random(digest([VERSION, seed, "dev-knowledge"]))
            batch, steps = rng.sample(range(2, 17), 2)
            left, right = rng.sample(range(10, 50), 2)
            exercises = (
                (
                    "accumulation",
                    (
                        f"单卡每个微批有{batch}个样本。累积{steps}个完整微批后更新一次，"
                        "每次更新使用几个样本？仅写数字。"
                    ),
                    batch * steps,
                ),
                (
                    "padding",
                    (
                        f"两个序列长度分别为{left}和{right}，都填充到其中较长的长度。"
                        "共需添加多少个填充词元？仅写数字。"
                    ),
                    abs(left - right),
                ),
            )
            for skill, prompt, answer in exercises:
                rows.append(
                    {
                        "id": digest([skill, prompt]),
                        "group_id": skill,
                        "split": split,
                        "task": "knowledge",
                        "skill": skill,
                        "difficulty": 2,
                        "messages": dialogue((prompt, str(answer))),
                    }
                )
        for row in rows:
            if groups.setdefault(row["group_id"], split) != split:
                raise ValueError("Cross-split group")
            for msg in row["messages"][::2]:
                identity = reward_question_key(msg["content"])
                if identity in prompts:
                    raise ValueError("Repeated prompt")
                prompts.add(identity)
        splits[split] = rows
    return splits, {
        "topics": knowledge["topics_sha256"],
        "cases": knowledge["files"]["cases.jsonl"],
    }


def publish(output, *, seed=42, count=8):
    """Publish an immutable, hash-bound curriculum with separate public and private test files."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as work:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        rows, source = _collect(Path(work) / "knowledge", seed, count)
        stage = Path(work) / "course"
        (stage / "sft").mkdir(parents=True)
        hashes = {}

        def write(name, items):
            raw = b"".join(map(encode, items))
            (stage / name).write_bytes(raw)
            hashes[name] = sha256(raw)

        for split in ("train", "dev"):
            write(
                f"sft/{split}.jsonl",
                (
                    {
                        "sample_id": row["id"],
                        "group_id": row["group_id"],
                        "document_id": row["group_id"],
                        "messages": row["messages"],
                        "task": row["task"],
                        "domain": row["skill"],
                        "split": split,
                        "difficulty": row["difficulty"],
                    }
                    for row in rows[split]
                ),
            )
        write("test.jsonl", rows["test"])
        write(
            "prompts.jsonl",
            (
                {"id": r["id"], "prompt": r["messages"][0]["content"]}
                for r in rows["test"]
            ),
        )
        stats = {
            split: Counter(r["task"] for r in items) for split, items in rows.items()
        }
        binding = {f"{s}.jsonl": hashes[f"sft/{s}.jsonl"] for s in ("train", "dev")}
        spec = {
            "seed": seed,
            "samples": len(rows["train"]),
            "field": "task",
            "weights": stats["train"],
            "sources": [
                {
                    "id": "crossed",
                    "kind": "jsonl",
                    "path": str(output.resolve() / "sft"),
                    "files": binding,
                    "dataset_version": VERSION,
                    "origin": "SYNTHETIC",
                }
            ],
            "source_limits": {"crossed": {"min_coverage": 1, "max_exposures": 1}},
        }
        write("spec.json", [spec])
        manifest = {
            "version": VERSION,
            "seed": seed,
            "groups": count,
            "stats": stats,
            "files": hashes,
            "source": source,
        }
        (stage / "manifest.json").write_bytes(encode(manifest))
        if (
            sha256(knowledge_zh.TOPICS.read_bytes()) != source["topics"]
            or sha256(knowledge_zh.CASES.read_bytes()) != source["cases"]
        ):
            raise ValueError("Knowledge source changed before publication")
        stage.rename(output)
        return manifest
