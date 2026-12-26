"""Verify a model's proposed answer from the visible question and sources alone.

These are deliberately closed grammars. In particular, failure to recognize a
source cannot establish that the requested information is absent.
"""
import re

from .scaling import Verdict
from .zh_format import REASONING_FIELDS, object_answer, valid_format
from .zh_steps import check_steps

VERSION = "zh-public-v3"
_UNCLEAR = Verdict("uncertain", "无法按支持的题型完整核对问题与资料，请检查题意和依据。")
_BAD_SUPPORT = Verdict("failed", "引文与问题所需的依据不一致，请核对主体、字段和全部相关记录。")
_WRONG = Verdict("failed", "答案与相关资料或题设不一致，请检查数值、前提和应否拒答。")
_LABEL = re.compile(r"\[([A-Za-z])\]\s*(.+)")
_HEADERS = {
    "请依据资料作答。", "逐步完成下面的问题。", "利用给定条件推理。", "先选出有用信息再处理。",
    "只根据这些同等可信的资料回答。", "请独立查阅以下同级来源。", "以这批等权记录为限。",
    "仅依据下列材料，不使用外部知识。无法确定写资料不足，同一字段的值互相矛盾写资料冲突。",
    "按要求完成下面的任务。", "我有一个问题需要你处理。", "请阅读这张任务单并给出所要求的内容。",
    "请依照题中约定作答。", "资料：", "材料：",
    "只写数字，缺记录写资料不足，矛盾写资料冲突，前提不符写前提错误。",
    "有记录写数字，缺记录写资料不足，矛盾写资料冲突，前提不符写前提错误。",
}
_FORMAT = re.compile(r"请?(?:只|仅)?(?:返回|输出|给出?|用|以)?[ \t]*JSON", re.IGNORECASE)
_NAME = r"[\u4e00-\u9fff]{1,6}?"
_WHEN = r"今天|昨天|前天|今日|昨日"
_NUM = r"(?:0|[1-9][0-9]{0,17})"
_TOPIC = rf"({_NAME})({_WHEN})?登记的([\u4e00-\u9fff]{{1,12}})总数"
_QUANTITY = rf"({_NAME})({_WHEN})?登记了?"
_COUNT = r"([本件张个份册箱台支][\u4e00-\u9fff]{0,10})"
_DATES = {"今日": "今天", "昨日": "昨天"}


def _layout(prompt, structured):
    """Parse all records, including unquoted ones. Never collapse repeated labels."""
    lines = [s.strip() for s in prompt.splitlines() if s.strip()]
    if not lines:
        return None
    if structured:
        # The archive questions append the format declaration to the question.
        marker = _FORMAT.search(lines[-1])
        if marker:
            lines[-1] = lines[-1][:marker.start()].strip()
            if not lines[-1]:
                lines.pop()
        elif _FORMAT.match(lines[0]):
            lines.pop(0)
        else:
            return None
    elif not any(s.startswith("[") for s in lines):
        lines = [s.strip() for s in re.split(r"(?<=。)", "".join(lines)) if s.strip()]
    if len(lines) < 2:
        return None
    question = lines.pop().removeprefix("问题：")
    sources = {}
    labelled = structured or any(s.startswith("[") for s in lines)
    for line in lines:
        if (not sources and line in _HEADERS) or re.fullmatch("资料[1-9][0-9]*", line):
            continue
        if labelled:
            match = _LABEL.fullmatch(line)
            if not match or match[1] in sources or not match[2].strip():
                return None
            sources[match[1]] = match[2].strip()
        else:
            sources[str(len(sources))] = line
    return (question, sources) if sources else None


def _supported(value, records, *, links=(), premise=None):
    """Require the complete support set, even if an omitted record contradicts a cited one."""
    if "evidence" in value and set(value["evidence"]) != set(records).union(links):
        return _BAD_SUPPORT
    distinct = set(records.values())
    if not distinct:
        conclusion = "资料不足"
    elif len(distinct) > 1:
        conclusion = "资料冲突"
    else:
        conclusion, = distinct
        if premise is not None:
            conclusion = str(int(premise) * 2) if premise == conclusion else "前提错误"
    return Verdict("passed") if value["answer"] == conclusion else _WRONG


def _registration(question, sources, value):
    # Drafts are explicitly marked as non-premises in both published versions.
    query = re.sub(rf"^草稿写的是{_NUM}(?:，不作为前提。|。请核对后只给出正确总数。)", "", question)
    query = query.removesuffix("请核对资料，在answer中写正确总数。")
    query = re.sub(r"^(?:请问|问)[：:]?", "", query)
    query = "".join(query.split())
    for opening, ending in (("帮我看下", "呗？"), ("查一下", "吧？"), ("能告诉我", "吗？"), ("想问问", "呢？")):
        if query.startswith(opening) and query.endswith(ending):
            query = query[len(opening):-len(ending)] + "是多少？"
            break
    premise = None
    counted = False
    if m := re.fullmatch(rf"{_TOPIC}是多少[？?]", query):
        name, when, item = m.groups()
    elif m := re.fullmatch(rf"既然{_TOPIC}是({_NUM})，翻倍后是多少[？?]", query):
        name, when, item, premise = m.groups()
    elif m := re.fullmatch(rf"{_QUANTITY}(?:多少|几){_COUNT}[？?]", query):
        name, when, item = m.groups()
        counted = True
    else:
        return _UNCLEAR

    ambiguous = rf"{_WHEN}|没|并非|未|不|猜测|如果|可能|并无|否认|从无"
    if re.search(ambiguous, name + "|" + item):
        return _UNCLEAR
    when = _DATES.get(when, when)
    records, guesses, topics = {}, {}, set()
    for label, line in sources.items():
        fact = "".join(line.split()).removesuffix("。")
        guess = fact.startswith("有人猜测")
        fact = fact.removeprefix("有人猜测")
        if m := re.fullmatch(rf"{_TOPIC}(?:为|是)({_NUM})", fact):
            who, time, obj, number = m.groups()
            is_count = False
        elif m := re.fullmatch(rf"{_QUANTITY}({_NUM}){_COUNT}", fact):
            who, time, number, obj = m.groups()
            is_count = True
        else:
            return _UNCLEAR
        # A negation, a conditional or a second date must not be absorbed into
        # the name and thereby make a related statement look irrelevant.
        if re.search(ambiguous, who + "|" + obj):
            return _UNCLEAR
        time = _DATES.get(time, time)
        if who != name or (when and time and when != time):
            continue
        if (when and not time) or is_count != counted:
            return _UNCLEAR
        if obj != item and not (counted and len(item) == 1 and obj.startswith(item)):
            continue
        topics.add((time, obj))
        (guesses if guess else records)[label] = number
    if len(topics) > 1 or (guesses and records):
        return _UNCLEAR
    if guesses:
        if len(set(guesses.values())) != 1:
            return _UNCLEAR
        return _supported(value, dict.fromkeys(guesses, "仅属推测"))
    return _supported(value, records, premise=premise)


_ARCHIVE_FIELDS = (
    (rf"({_NAME})几岁？只取数字。", "年龄"),
    (rf"({_NAME})的活动地点在哪？", "地点"),
    (rf"({_NAME})的活动日期是哪天？", "日期"),
    (rf"谁负责({_NAME})的活动？", "负责人"),
    (rf"({_NAME})是({_NAME})的什么人？", "与{}的关系"),
)
_FIELD = rf"(年龄|地点|日期|负责人|与{_NAME}的关系)为([0-9\u4e00-\u9fff-]{{1,24}})。"


def _archive(question, sources, value):
    for pattern, field in _ARCHIVE_FIELDS:
        if query := re.fullmatch(pattern, question):
            name = query[1]
            field = field.format(*query.groups()[1:])
            break
    else:
        return _UNCLEAR

    links, entries, records = {}, {}, {}
    for label, fact in sources.items():
        if m := re.fullmatch(rf"({_NAME})的唯一登记号为(P[0-9]+)。", fact):
            if m[1] == name:
                links[label] = m[2]
        elif m := re.fullmatch(rf"登记号(P[0-9]+)的档案记载，{_FIELD}", fact):
            entries[label] = m.groups()
        elif m := re.fullmatch(rf"({_NAME})的(?:同一项)?档案中，{_FIELD}", fact):
            if m[1] == name and m[2] == field:
                records[label] = m[3]
        elif not re.fullmatch(rf"{_NAME}的活动编号为D[0-9]+，签到点为[\u4e00-\u9fff]{{1,12}}。", fact):
            return _UNCLEAR
    if len(links) > 1 or (entries and not links):
        return _UNCLEAR
    joined = {label: entry for label, (key, attr, entry) in entries.items()
              if key in links.values() and attr == field}
    return _supported(value, {**records, **joined}, links=links if joined else ())


def public_check(prompt):
    """Compile a check once per non-arithmetic prompt. No suite row or reference is accepted."""
    if "state" in prompt and "citations" in prompt:
        from .zh_citation import citation_check
        return citation_check(prompt)
    structured = "json" in prompt.lower()
    kind = "json"
    if "answer" in prompt and "evidence" in prompt:
        kind = "evidence"
        if "steps" in prompt:
            kind = "reasoning"
        elif "confidence" in prompt:
            kind = "reliability"
    layout = _layout(prompt, structured)

    def check(text):
        if structured:
            value = object_answer(text)
            if not valid_format(kind, value):
                return Verdict("failed", "JSON 无效，请核对字段、类型和取值范围。")
            if kind == "json":
                return _UNCLEAR
        else:
            value = {"answer": text.strip()}
        if not layout:
            return _UNCLEAR
        question, sources = layout
        if structured:
            labels = value["evidence"]
            if (len(set(labels)) != len(labels) or not set(labels) <= sources.keys()
                    or ("升序" in prompt and labels != sorted(labels))):
                return Verdict("failed", "请检查引用标记是否存在、重复或顺序有误。")
            if kind == "reasoning":
                if (("按以下顺序输出：evidence" in prompt and tuple(value) != REASONING_FIELDS["evidence_first"])
                        or ("请按上述字段顺序输出。" in prompt and tuple(value) != REASONING_FIELDS["answer_first"])):
                    return Verdict("failed", "请核对题目指定的字段顺序。")
                return check_steps(question, sources, value)
        if "登记" in question:
            return _registration(question, sources, value)
        return _archive(question, sources, value)

    return check
