"""Check proposed steps against the visible, labelled Chinese reasoning tasks.

Only the closed question and fact grammars below can establish a pass. No
reference, task metadata or generator is available to these checks.
"""

import re

from .arithmetic import OPERATIONS, integer_answer
from .scaling import Verdict


_PERSON = r"[\u4e00-\u9fff]{1,3}"
_SITE = r"[\u4e00-\u9fff]{1,8}"
_NUMBER = r"(?:0|-?[1-9][0-9]{0,17})"
_DRAFT_NUMBER = r"(?:0|-?[1-9][0-9]{0,36})"
_DISTRACTOR = re.compile(rf"{_PERSON}上周在{_SITE}借了[0-9]{{1,10}}本书。")
_DAY = r"周[一二三四五六日]"
_SCOPE = rf"【{_DAY}·{_SITE}】"
_ACTION = r"借了|归还了|购买了|捐出了"
_BOOK = r"画册|字典|小说|杂志"
_RECORD_QUERY = re.compile(
    rf"({_PERSON})在({_SITE})于({_DAY})和({_DAY})共({_ACTION})多少本({_BOOK})？"
    r"写总数，任一天没有相应记录就写资料不足。steps按题中日期顺序写两次数量，资料不足时steps和evidence都填空数组。"
)
_RECORD = re.compile(rf"({_PERSON})({_DAY})在({_SITE})({_ACTION})([1-9][0-9]{{0,9}})本({_BOOK})。")
_OPERATIONS = {symbol: name for name, symbol in OPERATIONS.items()}
_CALCULATION = re.compile(
    rf"求({_PERSON})的最终值。steps依次填每步完成后的整数值，不含初始值。"
    rf"(?:草稿的各步结果为\[({_DRAFT_NUMBER}(?:, ?{_DRAFT_NUMBER}){{0,8}})\]。"
    r"请纠错，steps仍填正确结果，answer改为首个错误步号和正确最终值，中间用英文逗号连接，步号从1开始。)?"
)
_WEATHER = re.compile(
    r"(依照实际情况|如果只把现场天气反转（晴天变雨天，雨天变晴天）|如果只把天气改为(晴天|雨天))，"
    r"活动怎样安排？steps依次回答供电正常、无雨是否成立（是或否），answer写开场或延期。"
)
_UNCLEAR = Verdict("uncertain", "资料不完整、有歧义或不符合可复核的推理规则。")
_LENGTH = Verdict("failed", "请核对推理步骤的数量。")


def _unique(pattern, facts):
    matches = [m for fact in facts if (m := re.fullmatch(pattern, fact))]
    return matches[0] if len(matches) == 1 else None


def _wrong_step(index):
    return Verdict("failed", f"第{index}步与资料或前一步不一致，请核对。")


def _final(value, conclusion):
    if value["answer"] != str(conclusion):
        return Verdict("failed", "请核对最终答案与各步推导及问题要求是否一致。")
    return Verdict("passed")


def _calculation(query, facts, value):
    initial = _unique(rf"{query[1]}的初始值为({_NUMBER})。", facts)
    if not initial or len(facts) < 2:
        return _UNCLEAR
    operations = {}
    for fact in facts:
        if fact == initial[0]:
            continue
        match = re.fullmatch(rf"第([1-9])步对当前值执行 ([+×÷-]) ({_NUMBER})。", fact)
        if not match or int(match[1]) in operations:
            return _UNCLEAR
        operations[int(match[1])] = _OPERATIONS[match[2]], int(match[3])
    if sorted(operations) != list(range(1, len(facts))):
        return _UNCLEAR
    steps = value["steps"]
    if len(steps) != len(operations):
        return _LENGTH
    previous = int(initial[1])
    for index, proposed in enumerate(steps, 1):
        op, operand = operations[index]
        if op == "division" and (not operand or previous % operand):
            return _UNCLEAR
        if proposed != str(integer_answer(op, previous, operand)):
            return _wrong_step(index)
        previous = int(proposed)
    if query[2] is None:
        return _final(value, steps[-1])
    draft = [part.strip() for part in query[2].split(",")]
    if len(draft) != len(steps):
        return _UNCLEAR
    for index, (old, proposed) in enumerate(zip(draft, steps, strict=True), 1):
        if old != proposed:
            return _final(value, f"{index},{steps[-1]}")
    return _UNCLEAR


def _chain(start, pattern, facts, value):
    edges = {}
    for fact in facts:
        edge = re.fullmatch(pattern, fact)
        if not edge or edge[1] in edges:
            return _UNCLEAR
        edges[edge[1]] = edge[2]
    targets = set(edges.values())
    if len(targets) != len(edges) or edges.keys() - targets != {start}:
        return _UNCLEAR
    if len(value["steps"]) != len(edges):
        return _LENGTH
    current = start
    for index, proposed in enumerate(value["steps"], 1):
        if current not in edges:  # A disconnected cycle cannot support the whole chain.
            return _UNCLEAR
        if edges[current] != proposed:
            return _wrong_step(index)
        current = proposed
    return _final(value, current)


def _pair(value, first, second, conclusion):
    if len(value["steps"]) != 2:
        return _LENGTH
    if value["steps"][0] != str(first):
        return _wrong_step(1)
    if value["steps"][1] != str(second):
        return _wrong_step(2)
    return _final(value, conclusion)


def _conditions(query, facts, value):
    rule = _unique(rf"{_SITE}电力正常且无雨就开场，否则延期。", facts)
    power = _unique(rf"{_PERSON}确认现场(供电正常|停电)。", facts)
    weather = _unique(r"现场(晴朗|正在下雨)。", facts)
    if len(facts) != 3 or not (rule and power and weather):
        return _UNCLEAR
    powered, dry = power[1] == "供电正常", weather[1] == "晴朗"
    if query[2]:  # Older suites specify the hypothetical weather directly.
        dry = query[2] == "晴天"
    elif query[1] != "依照实际情况":
        dry = not dry
    return _pair(value, "是" if powered else "否", "是" if dry else "否",
                 "开场" if powered and dry else "延期")


def _reason(question, facts, value):
    if query := _CALCULATION.fullmatch(question):
        return _calculation(query, facts, value)
    if query := re.fullmatch(rf"从({_PERSON})开始还原到达次序。steps从第二位起依次填姓名。"
                             r"answer填最后到的人名。", question):
        return _chain(query[1], rf"({_PERSON})比({_PERSON})早到。", facts, value)
    if query := re.fullmatch(rf"从({_PERSON})起沿推荐关系走([1-9])步到谁？"
                             r"steps依次写出每一步到达的人名，answer写终点姓名。", question):
        if int(query[2]) != len(facts):
            return _UNCLEAR
        return _chain(query[1], rf"({_PERSON})推荐了({_PERSON})。", facts, value)
    if query := _WEATHER.fullmatch(question):
        return _conditions(query, facts, value)
    if question == "比较两个数。steps先写较小值再写较大值，answer写二者的非负差值。":
        pair = _unique(rf"{_PERSON}的两个测量值依次是({_NUMBER})和({_NUMBER})。", facts)
        if len(facts) != 1 or not pair:
            return _UNCLEAR
        low, high = sorted(map(int, pair.groups()))
        return _pair(value, low, high, high - low)
    if question == "求交集。steps依次写甲乙两组的唯一成员名。answer写共同成员姓名，若没有写空集。":
        a = _unique(rf"甲组仅有({_PERSON})。", facts)
        b = _unique(rf"乙组仅有({_PERSON})。", facts)
        if len(facts) != 2 or not (a and b):
            return _UNCLEAR
        return _pair(value, a[1], b[1], a[1] if a[1] == b[1] else "空集")
    if query := re.fullmatch(rf"规则为一次函数。steps填斜率、截距，answer写输入({_NUMBER})的输出。", question):
        a = _unique(rf"({_PERSON})对1的输出为({_NUMBER})。", facts)
        b = _unique(rf"({_PERSON})对2的输出为({_NUMBER})。", facts)
        if len(facts) != 2 or not (a and b) or a[1] != b[1] or a[2] == b[2]:
            return _UNCLEAR
        slope = int(b[2]) - int(a[2])
        intercept = int(a[2]) - slope
        return _pair(value, slope, intercept, slope * int(query[1]) + intercept)
    return _UNCLEAR


def _records(query, sources, value):
    who, place, first, second, action, item = query.groups()
    if first == second or not sources:
        return _UNCLEAR
    found = {}
    for label, text in sources.items():
        record = _RECORD.fullmatch(text)
        if not record:
            return _UNCLEAR  # Unknown wording cannot prove a missing record.
        person, day, site, verb, count, book = record.groups()
        if (person, site, verb, book) != (who, place, action, item) or day not in (first, second):
            continue
        if day in found:
            return _UNCLEAR
        found[day] = (label, int(count))
    if len(found) < 2:
        if value["steps"] or value["evidence"]:
            return Verdict("failed", "请核对两天的记录是否完整以及缺失时的输出要求。")
        return _final(value, "资料不足")
    (a, x), (b, y) = found[first], found[second]
    if value["evidence"] != sorted((a, b)):
        return Verdict("failed", "请核对引用的主体、日期、地点、动作和物品。")
    return _pair(value, x, y, x + y)


def check_steps(question: str, sources: dict[str, str], value: dict) -> Verdict:
    """Check a format-validated candidate. Examine *all* facts before its citations."""
    if query := _RECORD_QUERY.fullmatch(question):
        return _records(query, sources, value)
    if query := re.fullmatch(rf"仅看({_SCOPE})的记录。(.+)", question):
        question = query[2]
        facts = {}
        for label, text in sources.items():
            entry = re.fullmatch(rf"({_SCOPE})([^【】]+)", text)
            if not entry:
                return _UNCLEAR
            if entry[1] == query[1]:
                facts[label] = entry[2]
        if not facts:
            return _UNCLEAR
    else:
        facts = {label: text for label, text in sources.items() if not _DISTRACTOR.fullmatch(text)}
    verdict = _reason(question, facts.values(), value)
    if verdict.status == "passed" and value["evidence"] != sorted(facts):
        return Verdict("failed", "所引资料未完整且准确地支持各步推导，请核对引用。")
    return verdict
