"""Chinese proof-carrying SFT examples. Only prompt() goes to the decoder."""

from __future__ import annotations

import operator
from collections import Counter
from dataclasses import dataclass

from data.reasoning_corpus import normalize_prompt
from nanochat.reasoning.protocol import HEADINGS, condition_prompt, parse_completion


MODES = ("direct", "reasoning", "structured_reasoning")
SOURCE = "nanochat.original.zh-proof.v1"
_SPLITS = {"train": range(1, 13), "dev": range(13, 15), "test": range(15, 17)}
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


@dataclass(frozen=True)
class _Task:
    question: str
    plan: str
    operations: str


# All instances are authored here. No generated prose or external solutions.
_TASKS = {
    "math": _Task("有{a}盒球，每盒{b}个，送掉{c}个。还剩几个？", "求总量再减去赠送量", "*-"),
    "logic": _Task("甲比乙高{b}厘米，丙比甲高{c}厘米。乙高{a}厘米，丙高几厘米？", "从乙推出甲再推出丙", "++"),
    "code": _Task("执行 x={a}; x+= {b}; x*= {c} 后，x 是多少？", "跟踪两次赋值", "+*"),
    "commonsense": _Task("钟表显示{a}时整。再过{b}小时又过{c}小时，从当天零时累计几小时？", "先后累加两段时长", "++"),
    "multi_hop": _Task("学校", "先查学校再查村庄", "就读/位于"),
    "transitivity": _Task("名次", "沿先后关系推两步", "早于/早于"),
    "long_document": _Task("档案首段，甲仓入库{a}件。"
                           + "乙仓盘点完毕，丙仓暂停出库。" * 20
                           + "中段，甲仓新增{b}件。"
                           + "乙仓恢复营业，丙仓继续盘点。" * 20
                           + "末段，甲仓出库{c}件。若期初为零，甲仓结余几件？", "只合并甲仓三段记录", "+-"),
    "causal": _Task("每开一个阀门水位升{b}厘米，独立排水使水位降{c}厘米。开{a}个阀门再排水，净升几厘米？",
                    "合并独立升降效应", "*-"),
    "planning": _Task("两项任务耗时{a}分、{b}分，必须串行，中间还要等{c}分。最早几分钟完成？",
                      "累计任务和等待时长", "++"),
    "extraction": _Task("单据写着：丙=99，乙={b}，甲={a}，折扣={c}。求甲乙之和扣掉折扣后的数值。",
                        "选出甲乙再扣折扣", "+-"),
    "counterfactual": _Task("原有{a}元，计划赚{b}元后花{c}元。若改为赚{b}元后又赚{c}元，最后有几元？",
                            "替换支出为收入后汇总", "++"),
    "structured": _Task('记录 {"单价":{a},"数量":{b},"运费":{c}}。货款加运费共多少？', "读取字段计算总价", "*+"),
    "self_check": _Task("应计算({a}+{b})*{c}。草稿第一步写成{a}+{b}={wrong}。请纠正并给出最终数值。",
                        "重算草稿首步再相乘", "+*"),
}


def _graph(task, n):
    names = "松柏梅兰竹菊桃梨"
    x, y = divmod(n - 1, 4)
    if task == "multi_hop":
        start = f"小{names[x]}"
        mid = f"{names[y]}校"
        end = f"{names[(x + 2*y) % 8]}村"
        distractor = f"{names[(y+1) % 8]}校"
        facts = [f"{start}就读{mid}", f"{mid}位于{end}", f"{distractor}位于{names[(x+2*y+1) % 8]}村"]
        ask = f"{start}就读的学校位于哪个村？"
    else:
        start, mid, end = (f"选手{k}" for k in (n, n+2, n+1))
        facts = [f"{start}早于{mid}", f"{mid}早于{end}", f"选手{n+3}早于{mid}"]
        ask = f"从{start}沿明确列出的早于关系走两步，到达谁？"
    order = (2, 1, 0) if n in _SPLITS["test"] else ((1, 0, 2) if n % 2 else (0, 2, 1))
    question = "。".join(facts[i] for i in order) + "。" + ask
    return question, (start, mid, end), facts[:2], end, f"{end}←{mid}←{start}"


def _problem(task, n):
    if task in ("multi_hop", "transitivity"):
        return _graph(task, n)
    spec = _TASKS[task]
    a, b, c = n + 2, 2 + n % 5, 1 + n % 3
    question = spec.question
    for key, value in (("a", a), ("b", b), ("c", c), ("wrong", a + b + 1)):
        question = question.replace("{" + key + "}", str(value))
    if n in _SPLITS["test"]:
        question = "请按给定条件求解。\n" + question
    # The teacher is intentionally separate from executable step verification.
    intermediate = a * b if spec.operations[0] == "*" else a + b
    answer = {"+": intermediate + c, "-": intermediate - c, "*": intermediate * c}[spec.operations[1]]
    steps = [f"{a}{spec.operations[0]}{b}={intermediate}",
             f"{intermediate}{spec.operations[1]}{c}={answer}"]
    check = {"+": f"{answer}-{c}={intermediate}", "-": f"{answer}+{c}={intermediate}",
             "*": f"{answer}/{c}={intermediate}"}[spec.operations[1]]
    return question, (a, b, c), steps, str(answer), check


def cases(split: str) -> list[dict]:
    """Return a fresh, deterministic split for an experiment."""
    if split not in _SPLITS:
        raise ValueError("split must be train, dev or test")
    rows = []
    for task, spec in _TASKS.items():
        for n in _SPLITS[split]:
            question, _, steps, answer, check = _problem(task, n)
            row = dict(id=f"{SOURCE}.{task}.{n}", task=task, split=split, instance=n,
                       question=question, answer=answer, steps=steps, verification=check,
                       source=SOURCE, difficulty="retrieval+2" if task in {"long_document", "multi_hop"}
                       else "2", plan=spec.plan)
            row["quality"] = float(score(row, "structured_reasoning",
                                         target(row, "structured_reasoning"))["success"])
            row["verified"] = row["quality"] == 1.0
            rows.append(row)
    return rows


def prompt(row: dict, mode: str = "direct") -> str:
    """No access to labels, seed, task ID, or solution when building a prompt."""
    question = row["question"]
    if mode == "direct":
        return condition_prompt(question, "direct")
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}")
    instruction = ("仅用【推导】【答案】两段。" if mode == "reasoning" else
                   "依次给出【拆解】【推导】【校验】【答案】，校验用末步逆运算或逆向关系链。")
    return condition_prompt(question, "steps") + instruction + "每行一条关系或算式，乘除用*/，答案只写结果。"


def target(row: dict, mode: str = "direct") -> str:
    """Build *training* text. Validate via audit() before publishing any labels."""
    if mode == "direct":
        return row["answer"]
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}")
    parts = {"plan": row["plan"], "reasoning": "\n".join(row["steps"]),
             "verification": row["verification"], "final": row["answer"]}
    required = tuple(HEADINGS) if mode == "structured_reasoning" else ("reasoning", "final")
    return "\n".join(f"{HEADINGS[key]}\n{parts[key]}" for key in required)


def score(row: dict, mode: str, completion: str) -> dict:
    """Strict certificate metric. Never trusts stored steps, check, or final label."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}")
    task = _TASKS[row["task"]]
    n = row["instance"]
    if type(n) is not int or n not in _SPLITS[row["split"]]:
        raise ValueError("Wrong instance split")
    question, (a, b, c), *_ = _problem(row["task"], n)
    if question != row["question"]:
        raise ValueError("Question changed")
    if isinstance(a, str):
        # Derive the answer by following only the edges stated in the question.
        facts = question.split("。")[:-1]
        nodes, expected = [a], []
        for relation in task.operations.split("/"):
            prefix = nodes[-1] + relation
            edge, = (fact for fact in facts if fact.startswith(prefix))
            expected.append(edge)
            nodes.append(edge.removeprefix(prefix))
        result = nodes[-1]
        check = "←".join(reversed(nodes))
    else:
        op1, op2 = task.operations
        mid = _OPS[op1](a, b)
        result = _OPS[op2](mid, c)
        expected = (f"{a}{op1}{b}={mid}", f"{mid}{op2}{c}={result}")
        inverse = {"+": "-", "-": "+", "*": "/"}[op2]
        check = f"{result}{inverse}{c}={mid}"
    parsed = parse_completion(completion, "direct" if mode == "direct" else "steps")
    valid = parsed.format_valid and len(parsed.content.splitlines()) == 1
    outcome = parsed.content == str(result)
    process, verification, steps = None, None, []
    if mode != "direct":
        structured = mode == "structured_reasoning"
        valid &= (bool(parsed.plan_content) == structured
                  and bool(parsed.verification_content) == structured and parsed.step_count == 2)
        lines = (parsed.reasoning_content or "").splitlines()
        steps = [i < len(lines) and lines[i].strip() == line for i, line in enumerate(expected)]
        process = valid and all(steps)
        if structured:
            verification = parsed.verification_content == check
            process &= parsed.plan_content == task.plan and verification
    return dict(outcome_correct=outcome, process_correct=process, format_valid=valid,
                verification_correct=verification, step_scores=steps,
                success=valid and outcome and process is not False)


def audit(splits: dict[str, list[dict]]) -> dict:
    """Fail closed on mixed, missing or tampered labels and split overlap."""
    if splits.keys() != _SPLITS.keys():
        raise ValueError("Expected train/dev/test")
    prompts = set()
    for split, rows in splits.items():
        expected = Counter((t, n) for n in _SPLITS[split] for t in _TASKS)
        if Counter((r["task"], r["instance"]) for r in rows) != expected:
            raise ValueError("Duplicate, missing, or mislabeled instance")
        for row in rows:
            key = normalize_prompt(row["question"])
            if key in prompts:
                raise ValueError("Duplicate normalized prompt")
            prompts.add(key)
            identity = f"{SOURCE}.{row['task']}.{row['instance']}"
            if (row["split"] != split or row["source"] != SOURCE or row["id"] != identity
                    or row["verified"] is not True or not row["difficulty"]
                    or type(row["quality"]) is not float or row["quality"] != 1.0
                    or not all(score(row, m, target(row, m))["success"] for m in MODES)):
                raise ValueError(f"Refused unverified supervision {identity}")
    return {k: len(v) for k, v in splits.items()}
