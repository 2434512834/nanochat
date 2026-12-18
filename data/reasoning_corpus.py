"""Publish immutable reasoning data and a separate sealed evaluation bundle."""

import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unicodedata

from nanochat.reasoning.protocol import HEADINGS, REGION_SCHEMA_VERSION, condition_prompt
from nanochat.reasoning.verifier import VERIFIER_VERSION, format_answer, score_completion


SCHEMA_VERSION = 2
CORPUS_VERSION = "reasoning-corpus-v1"
SPLITS = ("train", "dev", "test")
BUNDLES = {"development": ("train", "dev"), "sealed_test": ("test",)}
PUBLICATION_FIELDS = ("schema_version", "corpus_version", "region_schema_version", "verifier_version", "seed")
PURCHASE_GRAPH = "net-payment:add-mul-sub"
ADDITION_GRAPH = "addition:add"
DIGIT_PREFIX = "digit-workflow:"
HELD_OUT_GRAPH = DIGIT_PREFIX + "extract_add_reverse"
ROUTES = ("extract_reverse", "extract_reverse_add", "extract_reverse_add_sub")


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_encode(value).encode("utf-8")).hexdigest()


def normalize_prompt(text):
    """Canonical text key shared by corpus and upstream exposure audits."""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _step(index, operation, refs, value):
    return {"id": f"s{index}", "op": operation, "inputs": refs, "result": value}


def _structured_parts(steps, value, unit, plan, inspection=None):
    trace = [_encode(step) for step in steps]
    if inspection is not None:
        trace.insert(0, _encode(inspection))
    return [
        {"type": "plan", "text": plan},
        {"type": "reasoning", "text": "\n".join(trace)},
        {"type": "verification", "text": _encode({"ref": "step:" + steps[-1]["id"], "value": value})},
        {"type": "final", "text": f"{value}{unit}"},
    ]


def teacher_completion(row):
    """Render the canonical visible expected completion for dataset admission."""
    parts = row["messages"][-1]["content"]
    if row["output_mode"] == "chat":
        return parts
    if row["output_mode"] == "direct":
        return parts[-1]["text"]
    return "\n".join(f"{HEADINGS[part['type']]}\n{part['text']}" for part in parts)


def _purchase(rng, *, new_numbers, new_names, new_wording, correction):
    low, high = (100, 930) if new_numbers else (2, 65)
    one, two = rng.sample(range(low, high + 1), 2)
    price = rng.randint(2, 13)
    discount = rng.randint(1, min((one + two) * price - 1, 49))
    facts = dict(first_quantity=one, second_quantity=two, unit_price=price, discount=discount)
    goal = {"kind": "net_payment", "unit": "元"}
    subject = rng.choice(("洛棠", "郁岑", "时照")) if new_names else rng.choice(("小林", "小路", "小周"))
    total = one + two
    amount = total * price
    value = amount - discount
    steps = [
        _step(1, "add", ["fact:first_quantity", "fact:second_quantity"], total),
        _step(2, "mul", ["step:s1", "fact:unit_price"], amount),
        _step(3, "sub", ["step:s2", "fact:discount"], value),
    ]
    if new_wording:
        prompt = f"账单记录 {subject}。首批 {one} 支，补购 {two} 支。每支 {price} 元，结账减免 {discount} 元。求实付金额。"
        family = "purchase.ledger"
    else:
        prompt = f"{subject}先买{one}支铅笔，又买{two}支，每支{price}元，总价优惠{discount}元。实际需要付多少元？"
        family = "purchase.story"
    candidate = {"facts": facts, "goal": goal, "steps": steps, "prompt": prompt, "answer": f"{value}元",
                 "template_family": family, "graph_signature": PURCHASE_GRAPH}
    inspection = None
    if correction:
        first_error = rng.choice((1, 2, 3))
        draft = [dict(step) for step in steps]
        draft[first_error - 1]["result"] += rng.choice((-1, 1, 2))
        # Cover both a wrong terminal answer and a coincidentally correct one.
        if first_error < 3 and rng.randrange(2):
            draft[2]["result"] += 1
        draft_text = "\n".join(_encode(step) for step in draft)
        candidate.update(draft=draft, prompt=prompt + "\n请找出草稿中最早的错误步骤并重算。\n" + draft_text)
        inspection = {"first_error": f"s{first_error}"}
    plan = "先算总支数，再算总价，最后减去优惠。"
    candidate["parts"] = _structured_parts(steps, value, "元", plan, inspection)
    return candidate


def _addition(rng, *, new_numbers, new_wording):
    low, high = (400, 900) if new_numbers else (4, 154)
    first, second = rng.sample(range(low, high + 1), 2)
    first, second = sorted((first, second))
    value = first + second
    steps = [_step(1, "add", ["fact:first", "fact:second"], value)]
    if new_wording:
        prompt = f"第一项是{first}，另一项是{second}。合计为多少？"
        family = "addition.combine"
    else:
        prompt = f"计算 {first} 加 {second} 等于多少。"
        family = "addition.expression"
    return {"facts": {"first": first, "second": second}, "goal": {"kind": "addition", "unit": ""}, "steps": steps,
            "prompt": prompt, "answer": str(value), "template_family": family, "graph_signature": ADDITION_GRAPH,
            "parts": _structured_parts(steps, value, "", "将两个整数相加。")}


def _digit_workflow(rng, *, new_numbers, new_names, new_wording, route):
    number = rng.randint(1000, 8000) if new_numbers else rng.randint(11, 998)
    # Changing the position of addition should alter the answer for the comparison.
    increment = rng.randint(1, 9)
    while int(str(number + increment)[::-1]) == int(str(number)[::-1]) + increment:
        number += 1
    alphabet = "NQVZ" if new_names else "ABDX"
    letters = rng.choices(alphabet, k=3)
    numbered = str(number)
    raw = f"{letters[0]}{numbered[0]}{letters[1]}{numbered[1:]}{letters[2]}"
    facts, steps = {"source": raw}, [_step(1, "extract_integer", ["fact:source"], number)]
    value = number
    action_labels = ["按原顺序提取 ASCII 数字并组成整数"]
    operations = {
        "extract_reverse": ("reverse",),
        "extract_reverse_add": ("reverse", "add"),
        "extract_reverse_add_sub": ("reverse", "add", "sub"),
        "extract_add_reverse": ("add", "reverse"),
    }[route]
    for op in operations:
        step_number = len(steps) + 1
        previous = f"step:s{step_number - 1}"
        if op == "reverse":
            value = int(str(value)[::-1])
            steps.append(_step(step_number, "reverse_digits", [previous], value))
            action_labels.append("倒转整数的十进制数位并舍弃前导零")
        elif op == "add":
            facts["increment"] = increment
            value += increment
            steps.append(_step(step_number, "add", [previous, "fact:increment"], value))
            action_labels.append(f"加{increment}")
        else:
            decrement = rng.randint(1, min(value, 8))
            facts["decrement"] = decrement
            value -= decrement
            steps.append(_step(step_number, "sub", [previous, "fact:decrement"], value))
            action_labels.append(f"减{decrement}")
    actions = "，然后".join(action_labels)
    if new_wording:
        prompt = f"输入串「{raw}」。算法要求依序执行：{actions}。给出返回值。"
        family = "digits.algorithm"
    else:
        prompt = f"处理字符串 {raw}：{actions}。求最终的整数。"
        family = "digits.string"
    return {"facts": facts, "goal": {"kind": "digit_workflow", "route": route, "unit": ""}, "steps": steps,
            "prompt": prompt, "answer": str(value), "template_family": family,
            "graph_signature": DIGIT_PREFIX + route, "parts": _structured_parts(steps, value, "", actions + "。")}


def _ordinary(rng):
    key = "".join(rng.choices("ABDFGKMNQRXZ", k=10))
    prompt = f"请将这张表单的原样回执编号 {key} 作为整条回复。"
    return {"facts": {}, "goal": {"kind": "ordinary"}, "prompt": prompt, "answer": key,
            "template_family": "ordinary.receipt", "graph_signature": None}


def _lccc_examples(directory):
    if directory is None:
        return
    from tasks.lccc import LCCC

    task = LCCC(directory, "train")
    seen = set()
    for index in range(task.num_examples()):
        decision = task.get_example_decision(index)
        messages = decision["messages"]
        if len(messages) < 2:
            continue
        prompt, answer = (message["content"] for message in messages[:2])
        digest = normalize_prompt(prompt)
        if (digest in seen or not digest or not answer.strip() or len(prompt) + len(answer) > 1024
                or "<|" in prompt or "<|" in answer):
            continue
        seen.add(digest)
        yield {"facts": {}, "goal": {"kind": "ordinary"}, "prompt": prompt, "answer": answer,
               "template_family": "ordinary.lccc", "graph_signature": None,
               "source_id": decision["sample_id"]}


def _group_payload(case):
    facts = dict(case["facts"])
    goal = case["goal"]
    if goal["kind"] == "ordinary":
        return ["ordinary", normalize_prompt(case["prompt"])]
    if goal["kind"] == "digit_workflow":
        # Different nonnumeric wrappers and names leave this problem unchanged.
        facts["source"] = "".join(ch for ch in facts["source"] if "0" <= ch <= "9")
    if goal["kind"] == "net_payment":
        facts["first_quantity"], facts["second_quantity"] = sorted((facts["first_quantity"], facts["second_quantity"]))
    if goal["kind"] == "arithmetic" and goal["operation"] in {"addition", "multiplication"}:
        facts["a"], facts["b"] = sorted((facts["a"], facts["b"]))
    return [facts, goal]


def _finish_row(case, *, task, split, mode, slice_name, source, episode_id=None, history=()):
    group_id = _digest(_group_payload(case))
    if mode == "chat":
        content = case["answer"]
    elif mode == "direct":
        content = [case["parts"][-1]]
    else:
        content = case["parts"]
    case.pop("parts", None)
    row = {**case, "schema_version": SCHEMA_VERSION, "task": task, "split": split, "output_mode": mode,
           "slice": slice_name, "group_id": group_id, "source": source,
           "messages": [*history, {"role": "user", "content": condition_prompt(case["prompt"], mode)},
                        {"role": "assistant", "content": content}]}
    if episode_id is not None:
        row.update(episode_id=episode_id, turn_index=len(history) // 2)
    row["sample_id"] = _sample_id(row)
    _check_row(row, split)
    return row


def _sample_id(row):
    return _digest([row["group_id"], row["task"], row["output_mode"], row["template_family"], row["messages"]])


def _purchase_episode(case):
    group_id = _digest(_group_payload(case))
    episode_id = _digest(["purchase-followup", group_id])
    kwargs = {"task": "purchase_total", "split": "test", "slice_name": "multi_turn",
              "source": "synthetic", "episode_id": episode_id}
    first = _finish_row(dict(case), mode="direct", **kwargs)
    followup = {**case, "prompt": "请根据上一轮给出的实付金额，把求解过程和校验逐步写出来。",
                "template_family": "purchase.followup"}
    second = _finish_row(followup, mode="steps", history=first["messages"], **kwargs)
    return [first, second]


_MIX = ("digit_workflow", "ordinary", "atomic", "purchase", "correction", "ordinary", "digit_workflow",
        "atomic", "ordinary", "purchase")
_TEST_MIX = ("held_graph", "ordinary", "atomic", "purchase", "correction", "digit_workflow", "purchase",
             "atomic", "digit_workflow", "purchase", "held_graph", "ordinary")


def generate_splits(*, train_count, dev_count, test_count, seed=42, lccc_dir=None):
    """Assign unique canonical problems to splits prior to rendering variants."""
    counts = dict(zip(SPLITS, (train_count, dev_count, test_count)))
    if type(seed) is not int or any(type(count) is not int or count <= 0 for count in counts.values()):
        raise ValueError("split counts must be positive integers and seed must be an integer")
    rng = random.Random(seed)
    splits = {name: [] for name in SPLITS}
    assigned = set()
    imported = iter(_lccc_examples(lccc_dir))
    for split, rows in splits.items():
        kind_choices = _TEST_MIX if split == "test" else _MIX
        verifiable_number = 0
        while len(rows) < counts[split]:
            index = len(rows)
            episode = split == "test" and index == counts[split] - 2
            kind = kind_choices[index % len(kind_choices)]
            round_index = index // len(kind_choices)
            test_slot = index % len(kind_choices)
            new_wording = split == "test" and test_slot in {2, 8}
            new_numbers = split == "test" and test_slot in {3, 7}
            new_names = split == "test" and test_slot in {5, 9}
            flags = {"new_numbers": new_numbers, "new_wording": new_wording, "new_names": new_names}
            slice_name = next((name for condition, name in ((new_wording, "new_wording"),
                                                           (new_numbers, "new_numbers"),
                                                           (new_names, "new_names")) if condition), "iid")
            source = "synthetic"
            for _ in range(10_000):
                if episode:
                    case = _purchase(rng, new_numbers=False, new_names=False, new_wording=False, correction=False)
                elif kind == "ordinary":
                    case = next(imported, None) if split == "train" else None
                    source = "lccc_train" if case is not None else "synthetic"
                    case = case or _ordinary(rng)
                    task, slice_name = "ordinary", "ordinary_control"
                elif kind == "atomic":
                    case = _addition(rng, new_numbers=new_numbers, new_wording=new_wording)
                    task = "addition"
                elif kind in {"purchase", "correction"}:
                    case = _purchase(rng, **flags, correction=kind == "correction")
                    task = "correction" if kind == "correction" else "purchase_total"
                else:
                    route = "extract_add_reverse" if kind == "held_graph" else ROUTES[(index + round_index) % len(ROUTES)]
                    case = _digit_workflow(rng, **flags, route=route)
                    task = "digit_workflow"
                    if kind == "held_graph":
                        slice_name = "new_operation_graph"
                group = _digest(_group_payload(case))
                if group not in assigned:
                    assigned.add(group)
                    break
            else:
                raise ValueError("unable to draw unique reasoning groups for configured split sizes")
            if episode:
                rows.extend(_purchase_episode(case))
                continue
            if task == "ordinary":
                mode = "chat"
            else:
                mode = "direct" if task != "correction" and verifiable_number % 4 == 3 else "steps"
                verifiable_number += 1
            rows.append(_finish_row(case, task=task, split=split, mode=mode, slice_name=slice_name, source=source))
    _audit_splits(splits)
    return splits


def _audit_splits(splits):
    groups, prompts, templates, graphs = {}, {}, {}, {}
    for split, rows in splits.items():
        groups[split] = {row["group_id"] for row in rows}
        prompts[split] = {normalize_prompt(row["prompt"]) for row in rows}
        templates[split] = {row["template_family"] for row in rows}
        graphs[split] = {row["graph_signature"] for row in rows}
        if len({row["sample_id"] for row in rows}) != len(rows):
            raise ValueError(f"duplicate sample IDs in {split}")
        _validate_episode_rows(rows)
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1:]:
            if groups[left] & groups[right] or prompts[left] & prompts[right]:
                raise ValueError(f"canonical groups or prompts cross {left}/{right}")
    for row in splits["test"]:
        if row["slice"] == "new_wording" and row["template_family"] in templates["train"] | templates["dev"]:
            raise ValueError("held-out template family crosses train/development")
        if row["slice"] == "new_operation_graph" and row["graph_signature"] in graphs["train"] | graphs["dev"]:
            raise ValueError("held-out graph crosses train/development")
    return {"group_disjoint": True, "normalized_prompt_disjoint": True, "episodes_contiguous": True,
            "test_wording_templates_disjoint": True, "test_operation_graphs_disjoint": True}


def _jsonl(rows):
    return ("\n".join(_encode(row) for row in rows) + "\n").encode("utf-8")


def _file_record(raw, rows):
    return {"sha256": hashlib.sha256(raw).hexdigest(), "rows": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "episodes": len({row["episode_id"] for row in rows if "episode_id" in row}),
            "tasks": dict(sorted(Counter(row["task"] for row in rows).items())),
            "modes": dict(sorted(Counter(row["output_mode"] for row in rows).items())),
            "slices": dict(sorted(Counter(row["slice"] for row in rows).items())),
            "sources": dict(sorted(Counter(row["source"] for row in rows).items()))}


def write_corpus(output_dir, sealed_test_dir, *, train_count=3000, dev_count=300, test_count=600,
                 seed=42, lccc_dir=None):
    """Write two mutually bound immutable bundles. Never replace an existing bundle."""
    splits = generate_splits(train_count=train_count, dev_count=dev_count, test_count=test_count,
                             seed=seed, lccc_dir=lccc_dir)
    return publish_splits(output_dir, sealed_test_dir, splits, seed=seed)


def publish_splits(output_dir, sealed_test_dir, splits, *, seed):
    """Publish precompiled reasoning rows through the same isolation and manifest checks."""
    development, sealed = (Path(item).expanduser().resolve() for item in (output_dir, sealed_test_dir))
    if development == sealed or development.is_relative_to(sealed) or sealed.is_relative_to(development):
        raise ValueError("development and sealed test directories must be distinct and non-nested")
    for target in (development, sealed):
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing corpus bundle: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for row in splits[split]:
            _check_row(row, split)
    audits = _audit_splits(splits)
    raw_splits = {split: _jsonl(rows) for split, rows in splits.items()}
    records = {split: _file_record(raw_splits[split], rows) for split, rows in splits.items()}
    config = {"schema_version": SCHEMA_VERSION, "corpus_version": CORPUS_VERSION,
              "region_schema_version": REGION_SCHEMA_VERSION, "verifier_version": VERIFIER_VERSION, "seed": seed}
    split_sha256 = {split: record["sha256"] for split, record in records.items()}
    publication_id = _digest([config, split_sha256])
    manifests = {}
    for bundle, names in BUNDLES.items():
        manifests[bundle] = {**config, "bundle": bundle, "publication_id": publication_id,
                             "split_sha256": split_sha256, "files": {split: records[split] for split in names},
                             "audit": audits}
    targets = {"development": development, "sealed_test": sealed}
    with TemporaryDirectory(prefix=f".{development.name}-", dir=development.parent) as dev_stage, \
            TemporaryDirectory(prefix=f".{sealed.name}-", dir=sealed.parent) as test_stage:
        stages = {"development": Path(dev_stage) / "bundle", "sealed_test": Path(test_stage) / "bundle"}
        for bundle, stage in stages.items():
            stage.mkdir()
            for split in BUNDLES[bundle]:
                (stage / f"{split}.jsonl").write_bytes(raw_splits[split])
            (stage / "manifest.json").write_bytes((_encode(manifests[bundle]) + "\n").encode("utf-8"))
        # Publish the test first and roll it back into its private stage if the
        # development publish fails. Never change an already published path.
        for target in targets.values():
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing corpus bundle: {target}")
        stages["sealed_test"].rename(sealed)
        try:
            stages["development"].rename(development)
        except BaseException:
            sealed.rename(stages["sealed_test"])
            raise
    return manifests


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def load_manifest(directory, *, expected_sha256=None):
    """Read a pinned local manifest without opening any referenced split file."""
    path = Path(directory) / "manifest.json"
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"reasoning manifest hash mismatch: {path}")
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("corpus_version") != CORPUS_VERSION or manifest.get("verifier_version") != VERIFIER_VERSION
            or manifest.get("region_schema_version") != REGION_SCHEMA_VERSION
            or type(manifest.get("seed")) is not int or manifest.get("bundle") not in BUNDLES
            or not _is_digest(manifest.get("publication_id"))):
        raise ValueError(f"invalid reasoning corpus manifest: {path}")
    split_sha256 = manifest.get("split_sha256")
    config = {key: manifest[key] for key in PUBLICATION_FIELDS}
    if (not isinstance(split_sha256, dict) or set(split_sha256) != set(SPLITS)
            or not all(map(_is_digest, split_sha256.values()))
            or _digest([config, split_sha256]) != manifest["publication_id"]):
        raise ValueError(f"invalid reasoning publication commitment: {path}")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(BUNDLES[manifest["bundle"]]):
        raise ValueError(f"invalid reasoning split roles: {path}")
    for split, record in files.items():
        if (not isinstance(record, dict) or record.get("sha256") != split_sha256[split]
                or type(record.get("rows")) is not int or record["rows"] <= 0):
            raise ValueError(f"invalid reasoning split record: {path}")
    return manifest


def _check_row(row, split, *, check_teacher=True):
    if (not isinstance(row, dict) or row.get("schema_version") != SCHEMA_VERSION or row.get("split") != split
            or row.get("output_mode") not in {"steps", "direct", "chat"} or not _is_digest(row.get("sample_id"))
            or not _is_digest(row.get("group_id")) or not isinstance(row.get("answer"), str) or not row["answer"]):
        raise ValueError("wrong row schema")
    messages = row.get("messages")
    if "episode_id" in row or "turn_index" in row:
        turn = row.get("turn_index")
        if not _is_digest(row.get("episode_id")) or type(turn) is not int or turn < 0:
            raise ValueError("invalid row episode identity")
    else:
        turn = 0
    if (not isinstance(messages, list) or len(messages) != 2 * (turn + 1)
            or not isinstance(messages[-1], dict) or set(messages[-1]) != {"role", "content"}
            or messages[-1]["role"] != "assistant"):
        raise ValueError("wrong row conversation")
    if row["group_id"] != _digest(_group_payload(row)) or row["sample_id"] != _sample_id(row):
        raise ValueError("wrong row identity")
    mode = row["output_mode"]
    if messages[-2] != {"role": "user", "content": condition_prompt(row["prompt"], mode)}:
        raise ValueError("model-visible prompt differs from approved renderer")
    if row["source"] not in {"synthetic", "lccc_train"} or (split != "train" and row["source"] == "lccc_train"):
        raise ValueError("wrong source for split")
    if mode == "chat":
        if row["task"] != "ordinary" or messages[-1]["content"] != row["answer"]:
            raise ValueError("wrong ordinary dialogue target")
        return
    if not check_teacher:
        return
    if row["answer"] != format_answer(row):
        raise ValueError("gold answer does not match the public task")
    typed = messages[-1]["content"]
    if (not isinstance(typed, list) or not typed or any(not isinstance(part, dict) or set(part) != {"type", "text"}
            or part["type"] not in HEADINGS or not isinstance(part["text"], str) for part in typed)):
        raise ValueError("wrong typed assistant parts")
    if mode == "direct" and [part["type"] for part in typed] != ["final"]:
        raise ValueError("direct supervision must be final-only")
    if row["goal"]["kind"] == "arithmetic":
        sections = {"A": ["final"], "B": ["reasoning", "final"],
                    "C": ["plan", "reasoning", "verification", "final"]}
        arm = row.get("arithmetic_arm")
        if (row["task"] != "arithmetic" or row["goal"].get("version") != 1
                or arm not in sections or [part["type"] for part in typed] != sections[arm]):
            raise ValueError("wrong arithmetic goal version or supervision sections")
    result = score_completion(row, teacher_completion(row))
    if result["reason_code"] != "ok":
        raise ValueError(f"teacher completion refused: {result['reason_code']}")


def _validate_episode_rows(rows):
    seen = set()
    for episode_id, turns in groupby(rows, key=lambda row: row.get("episode_id")):
        if episode_id is None:
            continue
        turns = list(turns)
        first = turns[0]
        if episode_id in seen or len(turns) < 2:
            raise ValueError("episode is noncontiguous or has no follow-up")
        seen.add(episode_id)
        for index, turn in enumerate(turns):
            if (turn["turn_index"] != index or any(turn[key] != first[key] for key in
                                                   ("split", "group_id", "slice", "facts", "goal", "answer"))):
                raise ValueError("episode indices or trusted task data disagree")
            if index > 0 and turn["messages"][:-2] != turns[index - 1]["messages"]:
                raise ValueError("episode prior gold history disagrees")


def load_split(directory, split, *, expected_manifest_sha256=None, check_teacher=True):
    """Read only the requested, role-qualified split and verify its byte identity."""
    directory = Path(directory)
    manifest = load_manifest(directory, expected_sha256=expected_manifest_sha256)
    if split not in manifest["files"]:
        raise ValueError(f"{split!r} split is not available in the {manifest['bundle']} bundle")
    record = manifest["files"][split]
    raw = (directory / f"{split}.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"reasoning split hash mismatch: {split}")
    rows = []
    for index, line in enumerate(raw.splitlines(), 1):
        try:
            row = json.loads(line)
            _check_row(row, split, check_teacher=check_teacher)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"invalid reasoning row {split}:{index}: {error}") from error
        rows.append(row)
    if len(rows) != record["rows"] or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"reasoning split count or sample identity mismatch: {split}")
    _validate_episode_rows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New train/dev output directory")
    parser.add_argument("--sealed-test-dir", type=Path, required=True, help="Separate new sealed test directory")
    parser.add_argument("--train-count", type=int, default=3000)
    parser.add_argument("--dev-count", type=int, default=300)
    parser.add_argument("--test-count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lccc-dir", type=Path, help="Optional LCCC Parquet root. Its train split supplies ordinary dialogs")
    args = parser.parse_args(argv)
    try:
        manifests = write_corpus(args.output_dir, args.sealed_test_dir, train_count=args.train_count,
                                 dev_count=args.dev_count, test_count=args.test_count, seed=args.seed,
                                 lccc_dir=args.lccc_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifests, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
