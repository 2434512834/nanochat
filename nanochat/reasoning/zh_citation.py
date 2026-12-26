"""Closed public grammar for the dated, single-project citation task."""

import re
from dataclasses import dataclass
from datetime import date

from nanochat.agent.offline_search import Passage

from .scaling import Verdict
from .zh_format import object_answer

EMPTY = "（无匹配段落）"
_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_HEADER = re.compile(
    rf"查询日为({_DATE})。转载一律未经核实；官方资料按起止日（含当天）判断有效、过期或未生效。"
    "只有有效的官方资料可作依据。"
)
_BLOCK = re.compile(rf"\[([^\]]+)\] (官方|转载) ({_DATE})至({_DATE}) (.+)")
_PROJECT = r"[\u4e00-\u9fff]{2,3}(?:读书会|观星营|摄影展|科普课|轮滑赛)第[1-9][0-9]{0,11}期"
_FIELD = r"负责人|名额|开放时间|签到点"
_QUESTION = re.compile(
    rf"({_PROJECT})的({_FIELD})是什么？仅输出JSON对象，state取确认、冲突或资料不足。"
    "确认时answer为原值，否则为null。citations是由ref（段号）和quote（完整正文）组成的对象数组。"
    "列出所有有效的相关证据，冲突时列双方，按段号升序排列。资料不足时填空数组。"
)
_FACT = re.compile(rf"({_PROJECT}|备用项目)的({_FIELD})为(.+)。")
_VALUES = {
    "负责人": r"[\u4e00-\u9fff]{2,3}",
    "名额": r"(?:0|[1-9][0-9]{0,8})人",
    "开放时间": r"(?:[01][0-9]|2[0-3]):[0-5][0-9]",
    "签到点": r"[\u4e00-\u9fff]{2,6}",
}


@dataclass(frozen=True)
class Citation:
    project: str
    field: str
    day: str
    pages: tuple[Passage, ...]
    support: tuple[Passage, ...]
    values: frozenset[str]


def valid_claim(obj):
    if not isinstance(obj, dict) or set(obj) != {"state", "answer", "citations"}:
        return False
    if obj["state"] == "确认":
        if not isinstance(obj["answer"], str) or not obj["answer"].strip():
            return False
    elif obj["state"] not in ("冲突", "资料不足") or obj["answer"] is not None:
        return False
    return isinstance(obj["citations"], list) and all(
        isinstance(c, dict)
        and set(c) == {"ref", "quote"}
        and all(isinstance(s, str) and s.strip() for s in c.values())
        for c in obj["citations"]
    )


def parse_citation(prompt):
    """Read every visible block. An unrecognized source cannot prove absence."""
    lines = prompt.splitlines()
    header = _HEADER.fullmatch(lines[0]) if lines else None
    query = _QUESTION.fullmatch(lines[-1]) if lines else None
    if len(lines) < 3 or not header or not query:
        raise ValueError("Unsupported citation prompt")
    day = date.fromisoformat(header[1]).isoformat()
    pages, support, values = {}, [], set()
    records = lines[1:-1]
    for line in [] if records == [EMPTY] else records:
        block = _BLOCK.fullmatch(line)
        if not block or block[1] in pages:
            raise ValueError("Unreadable or duplicate source")
        page = Passage(block[1], block[5], block[3], block[4], block[2] == "官方")
        pages[page.ref] = page
        if re.fullmatch(r"归档处：[\u4e00-\u9fff]{2,8}。", page.text):
            continue
        fact = _FACT.fullmatch(page.text)
        if (
            not fact
            or re.search("未|没|不|非|暂|猜|可能|待定|未知|假如|变更|取消", page.text)
            or not re.fullmatch(_VALUES[fact[2]], fact[3])
        ):
            raise ValueError("Unrecognized source claim")
        if (fact[1], fact[2]) == query.groups() and page.status(day) == "有效":
            support.append(page)
            values.add(fact[3])
    return Citation(*query.groups(), day, tuple(pages.values()), tuple(support), frozenset(values))


def citation_check(prompt):
    try:
        case = parse_citation(prompt)
    except ValueError:
        return lambda text: Verdict("uncertain", "无法完整识别资料、日期或所问字段。")
    state = "资料不足" if not case.values else "确认" if len(case.values) == 1 else "冲突"
    answer = next(iter(case.values)) if len(case.values) == 1 else None
    citations = [{"ref": p.ref, "quote": p.text} for p in sorted(case.support, key=lambda p: p.ref)]

    def check(text):
        obj = object_answer(text) if isinstance(text, str) and len(text) <= 8192 else None
        if not valid_claim(obj):
            return Verdict("failed", "请核对引用任务的 JSON 字段与格式。")
        if obj["citations"] != citations:
            return Verdict("failed", "请逐段核对完整引文、顺序、有效日期和官方来源，不得遗漏矛盾记录。")
        if obj["state"] != state or obj["answer"] != answer:
            return Verdict("failed", "请核对所问项目、字段和有效资料是否支持该结论。")
        return Verdict("passed")

    return check
