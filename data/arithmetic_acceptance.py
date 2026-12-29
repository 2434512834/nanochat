"""Freeze exact addition and bounded few-shot data for local GPU acceptance."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from data.arithmetic_corpus import ARMS
from data.reasoning_corpus import _finish_row, normalize_prompt, publish_splits
from nanochat.reasoning.arithmetic import integer_answer


SEED = 1406
SAMPLE_COUNTS = (1, 5, 10, 20)
TEST = {
    "one_digit": (100, 1.0), "two_digit": (500, 0.95), "carry": (200, 0.95),
    "three_digit": (200, 0.80), "two_term": (200, 0.95), "four_term": (200, 0.95),
    "eight_term": (100, 0.80), "sixteen_term": (100, 0.80), "chinese": (200, 0.80),
}
DEV = {
    "one_digit": 24, "two_digit": 64, "carry": 40, "three_digit": 32,
    "two_term": 36, "four_term": 48, "eight_term": 24, "sixteen_term": 24, "chinese": 32,
}
COMMON = (
    "请计算整数加法：{expr}。", "请算一算：{expr}。", "求下式的值：{expr}。",
    "这些整数的和是多少？{expr}。", "计算这个算式：{expr}。",
    "请写出 {expr} 的结果。", "下面各数相加的结果是多少？{expr}。",
)
DEV_CHINESE = (
    "纸条上的数字依次是{list}。请报告合在一起的数值。", "把记录{list}当成正整数加总，应得到什么数？",
)
TEST_CHINESE = (
    "报表只留了分项{list}，请补记合计栏。", "登记簿的分项数值依次为{list}。汇总格应填多少？",
    "小组把收集到的数量记为{list}。如果合并这些数量，一共有多少？",
    "账册上写了这些整数：{list}。将所有分项归到同一个总数时，结果是多少？",
)
INSTRUCTION = {
    "A": "只输出一行，格式为“答案：整数”。",
    "B": "从个位起写每列的小计、写下的数字、向下一列的进位。三者用半角逗号连写，各列用半角分号分开。"
         "先写“逐位：”，另起一行写“答案：整数”。",
    "C": "先写“计划：从个位向高位逐位相加”。再从个位起写每列的小计、写下的数字、向下一列的进位。"
         "三者用半角逗号连写，各列用半角分号分开。用“逐位：”开始该行，另起一行写“校验：”和去掉末项的部分和，"
         "最后另起一行写“答案：整数”。",
}


@dataclass(frozen=True)
class Case:
    operands: tuple[int, ...]
    kind: str
    form: str = COMMON[0]

    @property
    def key(self):
        return tuple(sorted(self.operands))


def column_steps(operands):
    columns, carry = [], 0
    for exponent in range(max(len(str(value)) for value in operands)):
        column = sum(value // (10 ** exponent) % 10 for value in operands)
        subtotal = integer_answer("addition", column, carry)
        carry, digit = divmod(subtotal, 10)
        columns.append((subtotal, digit, carry))
    return tuple(columns)


def carry_signature(pair):
    return tuple(tuple(sorted(value // (10 ** exponent) % 10 for value in pair)) for exponent in range(2))


def doc_id(key):
    return "arithmetic:add:" + "+".join(map(str, key))


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_rows(path, rows):
    path.write_text("".join(encode(row) + "\n" for row in rows), encoding="utf-8")


def render(case, arm, split):
    operands = case.operands
    columns = column_steps(operands)
    expected = sum(operands)
    digits = sum(digit * 10 ** i for i, (_, digit, _) in enumerate(columns))
    if digits + columns[-1][2] * 10 ** len(columns) != expected:
        raise ValueError("Column derivation does not reconstruct the answer")
    question = case.form.format(expr="+".join(map(str, operands)), list="、".join(map(str, operands)))
    prompt = question + INSTRUCTION[arm]
    answer = f"答案：{expected}"
    trace = "逐位：" + ";".join(",".join(map(str, column)) for column in columns)
    verification = sum(operands[:-1])
    reference = {
        "A": answer, "B": f"{trace}\n{answer}",
        "C": f"计划：从个位向高位逐位相加\n{trace}\n校验：{verification}\n{answer}",
    }[arm]
    sample_id = sha256(encode([split, case.kind, case.key, prompt]).encode()).hexdigest()
    return {
        "id": sample_id, "sample_id": sample_id, "kind": case.kind, "arm": arm, "split": split,
        "prompt": prompt, "question": question, "direct_prompt": question + INSTRUCTION["A"],
        "operands": operands, "operation_key": case.key, "expected": expected, "columns": columns,
        "verification": verification, "reference": reference, "template": case.form, "terms": len(operands),
        "max_operand_digits": max(len(str(value)) for value in operands),
    }


class Sampler:
    def __init__(self, seed, blocked):
        self.rng = Random(seed)
        self.blocked = set(blocked)

    def case(self, key, kind, forms=COMMON):
        operands = list(key)
        self.rng.shuffle(operands)
        return Case(tuple(operands), kind, self.rng.choice(forms))

    def draw(self, pool, count, kind, forms=COMMON):
        available = [key for key in pool if key not in self.blocked]
        if len(available) < count:
            raise ValueError(f"{kind} needs {count} distinct keys but has {len(available)}")
        keys = self.rng.sample(available, count)
        self.blocked.update(keys)
        return [self.case(key, kind, forms) for key in keys]

    def new(self, count, kind, arity, low, high, forms=COMMON):
        rows = []
        for _ in range(count * 30):
            key = tuple(sorted(self.rng.randrange(low, high) for _ in range(arity)))
            if key in self.blocked:
                continue
            self.blocked.add(key)
            rows.append(self.case(key, kind, forms))
            if len(rows) == count:
                return rows
        raise ValueError(f"Could not generate {count} unused {kind} operation keys")


def one_digit_forms(sampler, keys, count):
    variations = [Case(p, "one_digit", form) for key in keys for p in sorted({key, key[::-1]}) for form in COMMON]
    sampler.rng.shuffle(variations)
    first = {}
    for row in variations:
        first.setdefault(row.key, row)
    rows = list(first.values()) + [row for row in variations if row != first[row.key]][:count - len(first)]
    if len(rows) != count:
        raise ValueError("Too few distinct one-digit prompts for the selected operation keys")
    return rows


def make_splits(base_keys, seed):
    sampler = Sampler(seed, base_keys)
    one = list(combinations_with_replacement(range(10), 2))
    two = list(combinations_with_replacement(range(10, 100), 2))
    mixed = [(a, b) for a in range(10) for b in range(10, 100)]
    train, dev, test = [], [], []
    for target, count, quotas in ((test, 100, (7, 2)), (dev, DEV["one_digit"], (2, 1))):
        chosen = []
        for carry, quota in enumerate(quotas):
            pool = [key for key in one if column_steps(key)[0][2] == carry]
            chosen.extend(case.key for case in sampler.draw(pool, quota, "one_digit"))
        target.extend(one_digit_forms(sampler, chosen, count))
    # Hold out entire column digit-pair signatures, not only one ordering.
    base_signatures = {carry_signature(key) for key in base_keys
                       if len(key) == 2 and 10 <= min(key) <= max(key) < 100}
    groups = defaultdict(list)
    for key in two:
        signature = carry_signature(key)
        if (key not in sampler.blocked and signature not in base_signatures
                and any(column[-1] for column in column_steps(key))):
            groups[signature].append(key)
    signatures = sorted(groups)
    sampler.rng.shuffle(signatures)
    held_signatures = set()
    for target, count in ((test, 200), (dev, DEV["carry"])):
        pool = []
        while len(pool) < count:
            signature = signatures.pop()
            held_signatures.add(signature)
            pool.extend(groups[signature])
        target.extend(sampler.draw(pool, count, "carry"))
        sampler.blocked.update(pool)
    for target, counts, forms in ((test, {k: v[0] for k, v in TEST.items()}, TEST_CHINESE),
                                  (dev, DEV, DEV_CHINESE)):
        target.extend(sampler.draw(two, counts["two_digit"], "two_digit"))
        target.extend(sampler.draw(mixed, counts["two_term"], "two_term"))
        target.extend(sampler.new(counts["three_digit"], "three_digit", 2, 100, 1000))
        for arity, kind in ((4, "four_term"), (8, "eight_term"), (16, "sixteen_term")):
            target.extend(sampler.new(counts[kind], kind, arity, 0, 100))
        half = counts["chinese"] // 2
        target.extend(sampler.draw(two, half, "chinese", forms))
        target.extend(sampler.new(counts["chinese"] - half, "chinese", 4, 0, 100, forms))
    small = {
        count: {"dev": sampler.draw(two, 24, "two_digit"), "test": sampler.draw(two, 100, "two_digit")}
        for count in SAMPLE_COUNTS
    }
    train_two = [key for key in two if key not in sampler.blocked]
    sampler.rng.shuffle(train_two)
    by_carry = defaultdict(list)
    for key in train_two:
        by_carry[tuple(column[-1] for column in column_steps(key))].append(key)
    if len(by_carry) != 4 or any(len(rows) < 5 for rows in by_carry.values()):
        raise ValueError("Insufficient two-digit training carry strata for a balanced small cohort")
    pool = [sampler.case(by_carry[pattern][i], "two_digit", COMMON[:1])
            for i in range(5) for pattern in sorted(by_carry)]
    for count in SAMPLE_COUNTS:
        small[count]["train"] = pool[:count]
    train.extend(sampler.draw(train_two, len(train_two), "two_digit"))
    train.extend(sampler.draw(mixed, min(600, len(set(mixed) - sampler.blocked)), "two_term"))
    train.extend(sampler.new(360, "four_term", 4, 0, 10))
    train.extend(sampler.new(3200, "four_term", 4, 0, 100))
    evaluation_one = {case.key for case in (*dev, *test) if case.kind == "one_digit"}
    train_one = [key for key in one if key not in evaluation_one]
    train.extend(one_digit_forms(sampler, train_one, len(train_one) * 8))
    sampler.rng.shuffle(train)
    splits = {"train": train, "dev": dev, "test": test}
    verify_splits(splits, small, base_keys, held_signatures)
    return splits, small, held_signatures


def verify_splits(splits, small, base_keys, held_signatures):
    train_keys = {row.key for row in splits["train"]}
    exposed = set(base_keys) | train_keys
    for split in ("dev", "test"):
        rows = splits[split]
        keys = {row.key for row in rows}
        if exposed & keys:
            raise ValueError(f"Canonical BASE/arithmetic split overlap at {split}")
        exposed.update(keys)
    for row in splits["train"]:
        if len(row.operands) > 4 or max(row.operands) >= 100:
            raise ValueError("Extrapolation cohort exposed in specialized training")
        if len(row.operands) == 2 and min(row.operands) >= 10 and carry_signature(row.operands) in held_signatures:
            raise ValueError("Reserved carry signature exposed in specialized training")
    for count, fold in small.items():
        known = {case.key for case in fold["train"]}
        if len(known) != count or not known <= train_keys:
            raise ValueError(f"Wrong unique small-sample cohort for N={count}")
        for name in ("dev", "test"):
            keys = {case.key for case in fold[name]}
            if len(keys) != len(fold[name]) or keys & exposed:
                raise ValueError(f"Small-sample holdout overlap for N={count}/{name}")
            exposed.update(keys)
    for split, counts in (("dev", DEV), ("test", {key: value[0] for key, value in TEST.items()})):
        if Counter(case.kind for case in splits[split]) != counts:
            raise ValueError(f"Wrong evaluation counts for {split}")
    for split, rows in splits.items():
        prompts = [normalize_prompt(render(case, "B", split)["prompt"]) for case in rows]
        if len(prompts) != len(set(prompts)):
            raise ValueError(f"Duplicate prompt in {split}")


def publish_sft(root, rendered, seed):
    def native(row):
        case = {"facts": {"operands": row["operands"]}, "goal": {"kind": "ordinary"},
                "prompt": row["prompt"], "answer": row["reference"], "document_id": doc_id(row["operation_key"]),
                "template_family": row["template"], "graph_signature": f"integer-addition:{row['terms']}"}
        return _finish_row(case, task="ordinary", split=row["split"], mode="chat",
                           slice_name="new_wording" if row["kind"] == "chinese" else row["kind"], source="synthetic")

    publish_splits(root / "development", root / "sealed_test",
                   {name: [native(row) for row in rows] for name, rows in rendered.items()}, seed=seed)


def cpt_documents(rows, limit=530):
    chunks, keys, size = [], [], 0
    for row in rows:
        block = row["prompt"] + "\n" + row["reference"] + "\n"
        if chunks and size + len(block) > limit:
            yield {"text": "\n".join(chunks), "source_document": list(dict.fromkeys(keys))}
            chunks, keys, size = [], [], 0
        chunks.append(block)
        keys.append(doc_id(row["operation_key"]))
        size += len(block) + 1
    if chunks:
        yield {"text": "\n".join(chunks), "source_document": list(dict.fromkeys(keys))}


def publish(output, base_keys_file, seed=SEED):
    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite frozen arithmetic data: {output}")
    raw = base_keys_file.read_bytes()
    records = [tuple(json.loads(line)) for line in raw.splitlines()]
    if any(len(row) < 2 or any(type(x) is not int for x in row) or row != tuple(sorted(row)) for row in records):
        raise ValueError("Invalid BASE operation-key inventory")
    base_keys = set(records)
    if len(base_keys) != len(records):
        raise ValueError("Duplicated BASE operation keys")
    splits, small, signatures = make_splits(base_keys, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".arithmetic-") as staging:
        root = Path(staging) / "bundle"
        root.mkdir()
        mix = "BABBCABCBA"
        rendered = {"train": [render(case, mix[i % len(mix)], "train") for i, case in enumerate(splits["train"])]}
        for split in ("dev", "test"):
            for arm in ARMS:
                evaluation = [render(case, arm, split) for case in splits[split]]
                write_rows(root / (f"{split}.jsonl" if arm == "B" else f"{split}-{arm}.jsonl"), evaluation)
                if arm == "B":
                    rendered[split] = evaluation
        write_rows(root / "cpt-train.jsonl", cpt_documents(rendered["train"]))
        write_rows(root / "cpt-validation.jsonl", cpt_documents(rendered["dev"]))
        publish_sft(root / "sft-mixed", rendered, seed)
        for arm in ARMS:
            publish_sft(root / f"sft-{arm}",
                        {split: [render(case, arm, split) for case in rows] for split, rows in splits.items()}, seed)
        for count, fold in small.items():
            folder = root / "small" / f"n{count}"
            folder.mkdir(parents=True)
            rows = {split: [render(case, "B", split) for case in cases] for split, cases in fold.items()}
            publish_sft(folder, rows, seed)
            for split, data in rows.items():
                write_rows(folder / ("seen.jsonl" if split == "train" else f"{split}.jsonl"), data)
        manifest = {
            "seed": seed, "base_operation_keys": {"path": str(base_keys_file.resolve()), "count": len(base_keys),
                 "sha256": sha256(raw).hexdigest(), "scope": "explicit parsed integer additions in ModelScope Train"},
            "split_counts": {split: dict(Counter(case.kind for case in rows)) for split, rows in splits.items()},
            "unique_operations": {split: len({case.key for case in rows}) for split, rows in splits.items()},
            "test_one_digit_unique_operations": len({row.key for row in splits["test"] if row.kind == "one_digit"}),
            "one_digit_test_support": {
                "definition": "1-digit nonnegative operands, distinct commutative keys from ModelScope BASE and specialized Train",
                "operations": sorted({row.key for row in splits["test"] if row.kind == "one_digit"}),
                "one_digit_keys_in_base": sum(len(key) == 2 and 0 <= min(key) <= max(key) <= 9 for key in base_keys),
                "limits": "The 100 prompts repeat legal renderings of the retained operation keys. "
                          "The BASE-excluded no-carry cohort only contains cases with one zero operand.",
            },
            "test_thresholds": {key: {"count": count, "minimum_accuracy": score}
                                for key, (count, score) in TEST.items()},
            "held_out_carry_signatures": sorted(signatures),
            "main_evaluation_arm": "B", "supervised_arms_by_frequency": dict(Counter(mix)),
            "specialized_training_limits": {"terms": [2, 4], "max_operand_digits": 2},
            "small_sample_counts": SAMPLE_COUNTS, "small_sample_each_dev": 24, "small_sample_each_test": 100,
            "chain_prompt": COMMON[0].format(expr="{lhs}+{rhs}", list="") + INSTRUCTION["A"],
            "files": {path.relative_to(root).as_posix(): {"sha256": sha256(path.read_bytes()).hexdigest(),
                       "bytes": path.stat().st_size} for path in sorted(root.rglob("*")) if path.is_file()},
        }
        (root / "arithmetic_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")
        root.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-keys", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    result = publish(args.output, args.base_keys, args.seed)
    print(encode({key: result[key] for key in ("split_counts", "unique_operations", "test_one_digit_unique_operations")}))


if __name__ == "__main__":
    main()
