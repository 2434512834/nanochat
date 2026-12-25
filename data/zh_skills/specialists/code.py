"""Static Python tickets and input/output fixtures. No generated source is evaluated."""
from dataclasses import replace
from hashlib import sha256
import re

from data.capability_tasks import digest
from nanochat.training_routes.admission import parse_training_row, required_text, reward_question_key
from .. import zh_dialogue
from ..core import dialogue
from ..curriculum import SPLITS
from ..prompt_io import dump


EXTRA = ("string", "list", "dictionary", "absolute", "convert", "dedup", "examples",
         "unit_test", "structured", "spec_tests")
BASE = ("completion", "explanation", "function", "sql", "bug", "repair", "test", "cross_file")
IMPORTS = ("description_to_code", "explanation", "repair", "examples_to_function", "spec_to_tests")


def offline_code(stream, expected_sha256, seen):
    """Import trusted local JSONL labels only. Pin the source bytes, not the pathname."""
    origins, source_hash = {}, sha256()
    for line, raw in enumerate(stream, 1):
        source_hash.update(raw)
        entry = parse_training_row(raw)
        required = {"origin_id", "split", "kind", "difficulty", "prompt", "answer"}
        if not required <= entry.keys() or entry.keys() - required - {"tests", "function"}:
            raise ValueError(f"Unexpected offline code fields on line {line}")
        origin = required_text(entry["origin_id"], "origin_id")
        split, kind, level = entry["split"], entry["kind"], entry["difficulty"]
        if (split not in SPLITS or kind not in IMPORTS or type(level) is not int
                or not 1 <= level <= 5 or origins.setdefault(origin, split) != split):
            raise ValueError(f"Invalid code task or cross-split origin on line {line}")
        prompt = required_text(entry["prompt"], "prompt")
        reply = required_text(entry["answer"], "answer")
        key = reward_question_key(prompt)
        if key in seen:
            raise ValueError(f"Repeated offline code prompt on line {line}")
        seen.add(key)
        group = digest(["offline_code", origin])
        row = dict(id=digest([group, prompt, reply]), group_id=group, task="code", skill=kind,
                   task_family="code", level=level, difficulty=level, split=split, scoring="review",
                   messages=dialogue([prompt, reply]), origin_id=origin, generalization=[])
        tests = entry.get("tests")
        if "tests" in entry:
            if (not isinstance(tests, list) or not tests
                    or any(not isinstance(t, dict) or set(t) != {"args", "expected"}
                           or not isinstance(t["args"], list) for t in tests)):
                raise ValueError(f"Malformed input/output reference on line {line}")
            row["reference_inputs"] = tests
        if "function" in entry:
            name = required_text(entry["function"], "function")
            if (not tests or kind in ("explanation", "spec_to_tests")
                    or not re.fullmatch("[a-zA-Z][a-zA-Z_0-9]*", name)):
                raise ValueError(f"Invalid function test declaration on line {line}")
            row["code_suite"] = dict(function=name, tests=tests)
        yield row
    if not origins or source_hash.hexdigest() != expected_sha256:
        raise ValueError("Missing or changed offline code source")


def code(c):
    kind = c.variant(BASE + EXTRA)
    if kind in BASE:
        return zh_dialogue.code(replace(c, index=BASE.index(kind)))
    a, b = c.values()
    mark = c.rng.choice(("青", "花", "Q", "m", "竹"))
    key = mark + str(b)
    name = c.rng.choice(("solve", "extract", "process", "change")) + str(a)
    nums = [a, -b, b, a, 0]
    c.rng.shuffle(nums)
    tasks = {
        "string": ("反转字符串", "x[::-1]", [key, mark + key, ""], lambda x: x[::-1]),
        "list": (f"原序保留列表中小于{a}的整数", f"[v for v in x if v < {a}]",
                 [nums, [a, a-1], []], lambda x: [v for v in x if v < a]),
        "dictionary": (f"返回字典中键{key!r}对应的值，缺失时返回0", f"x[{key!r}] if {key!r} in x else 0",
                       [{key:a}, {mark:b}, {}], lambda x: x.get(key, 0)),
        "absolute": (f"计算输入整数与{a}之差的绝对值", f"abs(x - {a})", [a, b, -b], lambda x: abs(x-a)),
        "convert": ("把十进制整数字符串列表转成整数列表", "[int(v) for v in x]",
                    [[str(a), str(-b)], ["0"], []], lambda x: list(map(int, x))),
        "dedup": ("将整数列表去重并升序排列", "sorted(set(x))", [nums, [b,b], []],
                  lambda x: sorted(set(x))),
        "examples": ("函数是整数上的一次函数", f"{a} * x + {b}", [0, 1, -a], lambda x: a*x+b),
    }
    if kind in tasks:
        spec, formula, inputs, expected = tasks[kind]
        refs = [dict(args=[x], expected=expected(x)) for x in inputs]
        if kind == "examples":
            spec += f"，已知输入0得到{b}，输入1得到{a+b}，请推导一般形式"
        question = f"只写一个Python函数{name}(x)，{spec}。"
        answer = f"def {name}(x):\n    return {formula}"
        return [c.row(kind, question, answer, "review", code_suite=dict(function=name, tests=refs))]
    body = f"def {name}(x):\n    return x + {a}"
    references = [dict(args=[x], expected=x+a) for x in (0, b, -b)]
    if kind == "unit_test":
        target = c.rng.choice((a+b, a-b))
        return [c.row(kind, f"{body}\nassert {name}({b}) == {target}\n这条断言能否通过？只答能或不能。",
                      "能" if target == a+b else "不能", reference_inputs=references)]
    if kind == "structured":
        return [c.row(kind, f"{body}\n只输出JSON对象，用键value记录{name}({b})的整数返回值。",
                      dump({"value": a+b}), "json", reference_inputs=references)]
    question = f"函数{name}(x)应返回整数x加{a}。分别为输入0、{b}和{-b}写一条Python断言。"
    answer = "\n".join(f"assert {name}({ref['args'][0]}) == {ref['expected']}" for ref in references)
    return [c.row(kind, question, answer, "review", reference_inputs=references)]
