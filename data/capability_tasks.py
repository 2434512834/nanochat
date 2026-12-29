"""Generate Chinese SFT and free-generation suites with held-out capability tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile


VERSION = "capability-tasks-v2"
FACT_PROTOCOL = "diverse-facts-v1"
# Keep unrelated composition and binding inputs paired with the v1 baseline.
_INPUT_STREAM = "capability-tasks-v1"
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


def memory_group(split, entity, other, old, new, distractor, rng):
    intro = {
        "train": f"请登记：{entity} 的当前代号为 {old}。只回复已登记。",
        "dev": f"录入资料，{entity} 目前使用 {old}。请回答已登记。",
        "test": f"建一条档案：{entity} 现在的代号是 {old}。确认语只写已登记。",
    }[split]
    turns = {
        "register": (intro, "已登记"),
        "distractor": (f"登记 {other} 使用代号 {distractor}。只回复已登记。", "已登记"),
        "update": (f"更新 {entity} 的代号为 {new}。原代号保留为历史。只回复已更新。", "已更新"),
        "current": (f"{entity} 当前的代号是什么？只写代号。", new),
        "previous": (f"{entity} 更新前的代号是什么？只写代号。", old),
        "other": (f"{other} 的代号是什么？只写代号。", distractor),
    }
    # Preserve chronology while removing the fixed position of unrelated facts.
    order = ["register", "update"]
    order.insert(rng.randrange(3), "distractor")
    order.extend(rng.sample(MEMORY_TURNS[3:], 3))
    return [("memory", [turns[name] for name in order])], order


def grounding_group(split, entity, other, absent, original, revised, distractor, rng):
    templates = {
        "train": "依据记录回答。记录：{record}。{question}",
        "dev": "只采用本题给出的资料，不沿用旧答案。资料：{record}。{question}",
        "test": "档案摘录：{record}。请以这份摘录为准。{question}",
    }
    question = f"{entity} 当前使用什么代号？有记录只写代号，无记录只写{UNKNOWN}。"
    # Same slots, counts and distractor in a contrast. Missing changes only the
    # subject of one fact, never the number or alphabet of candidate codes.
    slots = [0, 1]
    if rng.randrange(2):
        slots.append(rng.randrange(2))
    rng.shuffle(slots)
    rows = []
    for task, name, code, answer in (
        ("grounding_original", entity, original, original),
        ("grounding_revised", entity, revised, revised),
        ("grounding_missing", absent, original, UNKNOWN),
    ):
        facts = [f"{name} 的代号为 {code}", f"{other} 的代号为 {distractor}"]
        record = "；".join(facts[i] for i in slots)
        rows.append((task, [(templates[split].format(record=record, question=question), answer)]))
    return rows


def everyday_groups(split, index, rng):
    """Independent random stream so enabling this pack preserves the original rows."""
    number = 1001 + 3 * index + SPLITS.index(split)
    item = rng.choice(("面包", "牛奶", "苹果", "橙汁", "酸奶"))
    price, qty = rng.randint(3, 18), rng.randint(2, 8)
    discount = rng.randint(1, price)
    minute, duration = rng.randrange(1440), rng.randint(15, 150)
    def clock(t):
        return f"{t // 60 % 24:02d}:{t % 60:02d}"

    a, b, c = rng.sample(("小林", "小周", "小吴", "小陈", "小方"), 3)
    intent, utterance = rng.choice((
        ("查件", ("快递到哪儿了", "包裹现在在哪", "能查一下物流进度吗")),
        ("退货", ("想把东西退回去", "买错了，怎么退货", "我不想要了，能退回去吗")),
        ("改址", ("能换个收货地址吗", "地址写错了，帮我改下", "想改成寄到公司")),
        ("催发货", ("麻烦早点发货", "能赶紧发出来吗", "急用，帮忙催一下发货")),
    ))
    rank = rng.randrange(3)
    evidence = rng.choice((f"每份{price}元", "当天送达"))
    requests = {
        "shopping": (f"订单{number}买了{qty}份{item}，每份{price}元，整单减{discount}元。实付多少元？只写数字。", str(price * qty - discount)),
        "time": (f"{number}次列车{clock(minute)}出发，行驶{duration}分钟到站。只写到站时间，格式为24小时制HH:MM。", clock(minute + duration)),
        "intent": (f"订单{number}，{utterance[SPLITS.index(split)]}？只选一项：查件、退货、改址、催发货。", intent),
        "ordering": (f"{number}号窗口前，{b}排在{c}前面，{a}又排在{b}前面。三人中谁排第{'一二三'[rank]}？只写名字。", (a, b, c)[rank]),
        "privacy": (f"把订单号{number}的最后两位换成两个星号，其他位保留。只写处理后的号码。", str(number)[:-2] + "**"),
        "json_order": (f"订单{number}订了{qty}份{item}。只返回JSON对象，品名用字符串，数量用整数，键为“品名”和“数量”。", json.dumps({"品名": item, "数量": qty}, ensure_ascii=False)),
        "code_trace": (f"Python 表达式 ({number} // {qty}) % {price} 的值是多少？只写整数。", str(number // qty % price)),
        "inventory": (f"{number}号仓库今日入库：上午{price}箱，下午{qty}箱。出库{discount}箱。库存净增多少箱？只写数字。", str(price + qty - discount)),
        "translation": (f"请把“订单{number}”译成英文。用 Order 开头，空一格后写编号，只写译文。", f"Order {number}"),
        "missing_info": (f"订单{number}买了{qty}份{item}，{evidence}。每份多少元？只写数字，无法确定写资料不足。", UNKNOWN if evidence == "当天送达" else str(price)),
        "correction": (f"{number}号桌原订{qty}份{item}，后来又加了{discount}份。有人说现在共{qty}份。请纠正，只写最新份数。", str(qty + discount)),
        "format": (f"取件码是{number}，请按“姓名-取件码”的格式回复，姓名填{a}，不要加其他内容。", f"{a}-{number}"),
    }
    return {task: [(task, [pair])] for task, pair in requests.items()}


_BINDING_TRAIN_QUERIES = (
    "请查一下{}的取件码，只回复四位数字。",
    "查找{}的包裹，用哪个号码取件？只写数字。",
    "{}要去拿包裹，请写出对应的取件码。",
    "替{}取件，需要什么号码？给我四位数。",
    "包裹收件人是{}，请只写他的取件码。",
    "把{}对应的四位号码发给我，不要解释。",
    "要领取包裹，{}需要出示哪组数字？",
    "我要帮{}拿快递。只返回取件码。",
)


def binding_groups(split, rng, *, varied_queries):
    """Ask both sides independently, then change only the wording of each query."""
    surnames = {"train": "林周许唐沈江", "dev": "陆蒋韩陈顾宋", "test": "罗叶秦何苏谢"}[split]
    names = [surname + rng.choice("宁阳安澄星宇晨晓嘉欣") for surname in rng.sample(surnames, 4)]
    # Disjoint pools, with all four digit positions varying in every split.
    pool = range(SPLITS.index(split), 10000, len(SPLITS))
    codes = [f"{number:04d}" for number in rng.sample(pool, 4)]
    lockers = rng.sample("松竹梅兰桂荷", 2)
    direct = [f"{name}的取件码是{code}。" for name, code in zip(names[:2], codes[:2], strict=True)]
    linked = [f"{name}的包裹在{locker}柜。" for name, locker in zip(names[2:], lockers, strict=True)]
    linked.extend(f"{locker}柜的取件码是{code}。" for locker, code in zip(lockers, codes[2:], strict=True))
    rewrite = {
        "train": _BINDING_TRAIN_QUERIES[0],
        "dev": "{}凭什么号码领取包裹？仅写四位取件码。",
        "test": "代{}领取包裹要输入哪四位数字？只给出号码。",
    }[split]
    groups = {}
    for task, facts, offset in (("binding_direct", direct, 0), ("binding_two_hop", linked, 2)):
        rng.shuffle(facts)
        evidence = "".join(facts) + "\n"
        if split == "train" and varied_queries:
            # Sampling wording must not perturb identities, codes or evidence order.
            rewrite = random.Random(digest([task, evidence])).choice(_BINDING_TRAIN_QUERIES)
        rows = []
        for domain, question in ((task, "{}的取件码是多少？只写四位数字。"), (task + "_rewrite", rewrite)):
            for index in (offset, offset + 1):
                rows.append((domain, [(evidence + question.format(names[index]), codes[index])]))
        groups[task] = rows
    return groups


def _diverse_groups(split, rng):
    """Create independent memory and grounding families with 0/1/2-hop queries."""
    def entities():
        names = set()
        while len(names) < 4:
            names.add("".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=8)))
        return rng.sample(sorted(names), 4)

    def references():
        names = entities()
        used = set(names)
        aliases, links = names, []
        for _ in range(SPLITS.index(split)):
            layer = entities()
            while used.intersection(layer):
                layer = entities()
            used.update(layer)
            links.extend(f"{a}指向{b}" for a, b in zip(layer, aliases, strict=True))
            aliases = layer
        rng.shuffle(links)
        mapping = "按下列映射逐级查找，" + "；".join(links) + "。" if links else ""
        return names, aliases, mapping

    # Equal-width identifiers, no split prefix or index in a target. Give every
    # subject the same two events and sample a chronology independent of role.
    codes = [f"{n:010d}" for n in rng.sample(range(10**10), 9)]
    names, aliases, mapping = references()
    target, other = rng.sample(range(3), 2)
    events = [0, 1, 2] * 2
    rng.shuffle(events)
    seen, turns, order = set(), [], []
    for i in events:
        update = i in seen
        verb = "更新" if update else "登记"
        code = codes[i + 3] if update else codes[i]
        turns.append((f"{verb} {names[i]} 的代号为 {code}。只回复已{verb}。", f"已{verb}"))
        order.append("update" if update else "register")
        seen.add(i)
    questions = [("current", target, "当前", codes[target + 3]),
                 ("previous", target, "更新前", codes[target]),
                 ("other", other, "当前", codes[other + 3])]
    rng.shuffle(questions)
    for role, i, when, answer in questions:
        turns.append((f"{mapping}{aliases[i]} {when}的代号是什么？只写代号。", answer))
        order.append(role)

    names, aliases, mapping = references()
    target, swap = rng.sample(range(3), 2)
    query = f"{mapping}{aliases[target]} 当前使用什么代号？有记录只写代号，无记录只写{UNKNOWN}。"
    facts = codes[6:]
    swapped = facts.copy()
    swapped[target], swapped[swap] = facts[swap], facts[target]
    missing = names.copy()
    missing[target] = names[3]
    rows = []
    for task, subjects, values, answer in (
        ("grounding_original", names, facts, facts[target]),
        ("grounding_revised", names, swapped, swapped[target]),
        ("grounding_missing", missing, facts, UNKNOWN),
    ):
        record = "；".join(f"{subjects[i]} 的代号为 {values[i]}" for i in range(3))
        rows.append((task, [(f"依据本题记录回答。记录：{record}。{query}", answer)]))
    rng.shuffle(rows)
    return [("memory", turns)], order, rows


def _format_group(split, task_family, group_id, transcripts, turn_names):
    """Build training transcripts and per-turn evaluation cases for one group."""
    rows, cases = [], []
    for transcript_index, (task, turns) in enumerate(transcripts):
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
            if task == "json_order":
                case["scoring_rule"] = "json_object_v1"
            if task_family == "memory":
                case.update(episode_id=group_id, turn_index=turn_index)
                case["domain"] = f"memory_{turn_names[turn_index]}"
            if task_family == "grounding":
                case["contrast_id"] = group_id
            if task_family in ("binding_direct", "binding_two_hop"):
                case.update(id=f"{group_id}-{task}-{transcript_index}",
                            contrast_id=f"{group_id}-{task}", contrast_kind="binding")
            cases.append(case)
            messages.append({"role": "assistant", "content": answer})
        rows.append({
            "generator_version": VERSION, "split": split, "task": task,
            "group_id": group_id, "sample_id": digest(messages), "messages": messages,
            "answer": turns[-1][1],
        })
    return rows, cases


def generate_split(split, count, seed, *, everyday=False, binding=False, varied_queries=False,
                   diverse_facts=False):
    if split not in SPLITS or type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("Expected a valid split, positive count and integer seed")
    if type(binding) is not bool or type(varied_queries) is not bool or (varied_queries and not binding):
        raise ValueError("Expected boolean flags; varied queries require --binding")
    if type(diverse_facts) is not bool:
        raise ValueError("Expected boolean diverse_facts")
    rng = random.Random(digest([_INPUT_STREAM, split, seed]))
    prefix = {"train": "A", "dev": "G", "test": "N"}[split]
    rows, cases = [], []
    for index in range(count):
        entity = f"{prefix}{index:06d}"
        codes = [f"{entity}{label}{rng.randrange(100):02d}" for label in "UVZ"]
        facts = random.Random(digest([VERSION, "facts", split, seed, index]))
        facts.shuffle(codes)
        names = [f"{prefix}{index:06d}{suffix}" for suffix in facts.sample("ABCDEFGHJKLMNPQRST", 3)]
        memory, turn_names = memory_group(split, *names[:2], *codes, facts)
        # Use a split-distinct numeric residue and unique index for numeric-only prompts.
        digits = f"{index + 1}{SPLITS.index(split) + 1}{rng.randrange(10)}"
        increment = rng.randint(2, 31)
        groups = {
            "composition": composition_group(split, entity, digits, increment,
                                             COMPOSITIONS[split][index % len(COMPOSITIONS[split])]),
            "composition_atomic": composition_group(split, entity, digits, increment,
                                                    ATOMICS[index % len(ATOMICS)]),
            "memory": memory,
            "grounding": grounding_group(split, *names, *codes, facts),
        }
        if diverse_facts:
            stream = random.Random(digest([VERSION, FACT_PROTOCOL, split, seed, index]))
            groups["memory"], turn_names, groups["grounding"] = _diverse_groups(split, stream)
        if everyday:
            groups.update(everyday_groups(split, index, random.Random(digest([seed, split, index]))))
        if binding:
            binding_rng = random.Random(digest([_INPUT_STREAM, "binding", seed, split, index]))
            groups.update(binding_groups(split, binding_rng, varied_queries=varied_queries))
        for task_family, transcripts in groups.items():
            identity = [VERSION, split, seed, task_family, index]
            if diverse_facts and task_family in ("memory", "grounding"):
                identity.append(FACT_PROTOCOL)
            group_id = digest(identity)
            group_rows, group_cases = _format_group(split, task_family, group_id, transcripts, turn_names)
            rows.extend(group_rows)
            cases.extend(group_cases)
    return rows, cases


def write_dataset(output_dir, *, train_count=300, dev_count=30, test_count=60, seed=42,
                  everyday=False, binding=False, varied_queries=False, diverse_facts=False):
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
    if everyday:
        manifest["everyday"] = True
    if binding:
        manifest["binding"] = True
    if varied_queries:
        manifest["varied_queries"] = True
    if diverse_facts:
        manifest["fact_protocol"] = FACT_PROTOCOL
    with tempfile.TemporaryDirectory(prefix=f".{target.name}.", dir=target.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        previous_hashes = set()
        for split, count in counts.items():
            rows, cases = generate_split(split, count, seed, everyday=everyday, binding=binding,
                                         varied_queries=varied_queries, diverse_facts=diverse_facts)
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
    from nanochat.training_routes.admission import parse_training_row
    rows = [parse_training_row(line) for line in payload.decode("utf-8").splitlines()]
    count = manifest["groups_per_family"][split]
    if "fact_protocol" in manifest and manifest["fact_protocol"] != FACT_PROTOCOL:
        raise ValueError("Unsupported fact_protocol")
    expected, _ = generate_split(split, count, manifest["seed"], everyday=manifest.get("everyday", False),
                                 binding=manifest.get("binding", False),
                                 varied_queries=manifest.get("varied_queries", False),
                                 diverse_facts="fact_protocol" in manifest)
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
    parser.add_argument("--everyday", action="store_true", help="Include Chinese everyday tasks")
    parser.add_argument("--binding", action="store_true", help="Include paired direct and two-hop entity lookup")
    parser.add_argument("--diverse-facts", action="store_true",
                        help="Enable counterfactual swaps, balanced roles and held-out alias chains")
    parser.add_argument("--varied-queries", action="store_true",
                        help="Vary training paraphrases of --binding questions at fixed example count")
    args = parser.parse_args(argv)
    try:
        manifest = write_dataset(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
