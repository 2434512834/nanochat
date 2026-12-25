"""Offline knowledge, staged search and block-level citation lessons.

Only the requested stage is scored. A stage sees the records already retrieved
for that stage, never the next hit list or the private rubric.
"""
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from string import ascii_uppercase

from advanced_llm import web
from nanochat.agent.offline_search import Passage, rerank, retrieve
from .prompt_io import dump


@dataclass(frozen=True)
class _Case:
    project: str
    code: str
    field: str
    values: list
    day: date

    @property
    def today(self):
        return self.day.isoformat()


def _case(c):
    lead, *staff = c.names(5, similar=c.level >= 4)
    name = c.rng.choice(("读书会", "观星营", "摄影展", "科普课", "轮滑赛"))
    project = f"{lead}{name}第{c.index + 1}期"
    code = f"{c.rng.choice(ascii_uppercase)}{c.rng.randrange(10000, 99999)}"
    field = c.variant(("负责人", "名额", "开放时间", "签到点"))
    choices = {
        "负责人": staff,
        "名额": [f"{n}人" for n in c.rng.sample(range(12, 300), 4)],
        "开放时间": [f"{h:02d}:00" for h in c.rng.sample(range(7, 21), 4)],
        "签到点": c.rng.sample(("北门", "西厅", "东站", "主楼", "前台", "南院"), 4),
    }
    day = date(2025, 1, 1) + timedelta(days=c.rng.randrange(1200))
    return _Case(project, code, field, choices[field], day)


def _row(c, skill, request, target, rejected, *, history=(), **private):
    def render(value):
        return value if isinstance(value, str) else dump(value)

    return c.row(skill, request, render(target), scoring="rubric", history=history,
                 holdout=["entity"], rubric=dict(skill=skill, **private), rejected=render(rejected))


def knowledge(c):
    """Resolve a join in a local register, then supersede the old entry in dialogue."""
    case = _case(c)
    project, code, field = case.project, case.code, case.field
    old, new, other, _ = case.values
    distractor = code[0] + str(int(code[1:]) + 1)
    facts = [f"{project}对应{code}", f"{code}的{field}为{old}", f"{distractor}的{field}为{other}"]
    c.rng.shuffle(facts)
    prompt = "活动知识库：" + "；".join(facts) + f"。{project}的{field}是什么？只写原值。"
    update = (f"{case.today}更新：{code}的{field}改为{new}，{distractor}保持不变。"
              f"请把{project}的变更告诉参与者，按“项目全称的{field}已从旧值改为新值。”回复。")
    reply = f"{project}的{field}已从{old}改为{new}。"
    return [
        _row(c, "kb_join", prompt, old, other, value=old),
        _row(c, "kb_update", update, reply, f"{project}的{field}已从{new}改为{old}。",
             history=(prompt, old), project=project, field=field, old=old, new=new),
    ]


def _pages(c, case, subject, field, *, mode="known"):
    """Synthesize local HTML snapshots with noisy adjacent blocks and dated sources."""
    current, old, future, rumor = case.values
    entries = [(old, -60, -1, True), (future, 1, 40, True), (rumor, -1, 30, False)]
    if mode != "missing":
        entries.append((current, -3, 30, True))
    if mode == "conflict":
        entries.append((future, -3, 30, True))
    result = []
    for sid, (value, first, last, official) in zip(c.rng.sample(ascii_uppercase, len(entries)), entries):
        paragraphs = [f"{subject}的{field}为{value}。", f"归档处：{c.site()}。"]
        c.rng.shuffle(paragraphs)
        html = "<main>" + "".join(f"<p>{p}</p>" for p in paragraphs) + "</main>"
        _, page = web.extract(html, f"https://archive.example/{sid}")
        since, until = ((case.day + timedelta(days=d)).isoformat() for d in (first, last))
        for i, block in enumerate(page["blocks"], 1):
            result.append(Passage(f"{sid}.{i}", block["text"], since, until, official))
    # A valid official notice for a different subject must not be used as evidence.
    result.append(Passage("Other.1", f"备用项目的{field}为{old}。", case.today, case.today, True))
    c.rng.shuffle(result)
    return result


def _show(passages):
    return "\n".join(f"[{p.ref}] {'官方' if p.official else '转载'} {p.since}至{p.until} {p.text}"
                     for p in passages)


def _rules(case):
    return (f"查询日为{case.today}。转载一律未经核实；官方资料按起止日（含当天）判断有效、过期或未生效。"
            "只有有效的官方资料可作依据。")


def search(c):
    case = _case(c)
    project, code, field = case.project, case.code, case.field
    value, old = case.values[:2]
    request = f"{project}的{field}是什么？"
    known = c.rng.choice((True, False))
    context = f"官方已确认{project}的{field}为{value}。" if known else "我手头只有活动名称。"
    decision = "直答" if known else "搜索"
    first_query = f"{project} 项目编号"
    second_query = f"{code} {field}"
    first = Passage("Index.1", f"{project}的项目编号为{code}。", case.today, case.today, True)
    other = Passage("Index.2", f"备用项目的项目编号为{code}X。", case.today, case.today, True)
    pages = _pages(c, case, code, field) + [first, other]
    directory = rerank(retrieve(pages, first_query), first_query, case.today)
    candidates = retrieve(pages, second_query)
    c.rng.shuffle(candidates)
    ranked = rerank(candidates, second_query, case.today)
    refs = [p.ref for p in ranked]
    listing = f"{_rules(case)}\n{_show(candidates)}\n检索词为“{second_query}”。"
    recall = f"{listing}找出正文含两个完整检索词的所有段落，暂不核验来源。仅输出段号JSON数组，顺序不限。"
    rank = (f"{listing}仅保留正文含两个完整检索词的段落，依次按有效、过期、未生效、未经核实排序。"
            "同类按起始日降序，再按段号字典序升序。仅输出段号JSON数组。")
    # Rank/recall prompts are intentionally unordered. No gold ranking is shown.
    metadata = dict(query=second_query, candidates=[asdict(p) for p in candidates], as_of=case.today)
    followup = (f"{request}按项目编号检索详情。首轮搜索返回：\n{_show(directory)}\n"
                "请用编号值和待查字段改写第二次查询。仅输出这两个词，空格分隔。")
    facts = directory + ranked
    c.rng.shuffle(facts)
    final = (f"{request}{_rules(case)}\n{_show(facts)}\n"
             f"仅输出JSON对象，answer按“项目全称的{field}为值。”填写，"
             "citations按项目对应编号、编号对应详情的顺序列出两个支持段号。")
    answer = dict(answer=f"{project}的{field}为{value}。", citations=[first.ref, refs[0]])
    return [
        _row(c, "search_decision", f"{context}{request}资料足够则直答，否则搜索。仅写直答或搜索。",
             decision, "搜索" if known else "直答", value=decision),
        _row(c, "query_rewrite", f"{request}本地索引先查项目编号。仅输出项目全称和“项目编号”两个词，空格分隔。",
             first_query, f"{project} {field}", query=first_query),
        _row(c, "retrieval", recall, sorted(refs), refs[1:], **metadata),
        _row(c, "rerank", rank, refs, refs[::-1], **metadata),
        _row(c, "multi_hop", followup, second_query, first_query, query=second_query),
        _row(c, "grounded_generation", final, answer,
             dict(answer=f"{project}的{field}为{old}。", citations=[first.ref, refs[1]]),
             project=project, field=field, as_of=case.today, candidates=[asdict(p) for p in facts]),
    ]


def _claim(state, value, support):
    return dict(state=state, answer=value,
                citations=[dict(ref=p.ref, quote=p.text) for p in sorted(support, key=lambda p: p.ref)])


def citation(c):
    case = _case(c)
    mode = c.variant(("known", "missing", "conflict"))
    pages = _pages(c, case, case.project, case.field, mode=mode)
    header = f"{_rules(case)}\n{_show(pages)}\n"
    relevant = [p for p in pages if case.project in p.text]
    statuses = {p.ref: p.status(case.today) for p in relevant}
    check = (f"{header}对正文提及{case.project}的所有段落做来源核验。仅输出JSON对象，"
             "键为段号，值取有效、过期、未生效、未经核实。")
    question = (f"{header}{case.project}的{case.field}是什么？仅输出JSON对象，state取确认、冲突或资料不足。"
                "确认时answer为原值，否则为null。citations是由ref（段号）和quote（完整正文）组成的对象数组。"
                "列出所有有效的相关证据，冲突时列双方，按段号升序排列。资料不足时填空数组。")
    state = dict(known="确认", missing="资料不足", conflict="冲突")[mode]
    answer = _claim(state, case.values[0] if mode == "known" else None,
                    [p for p in relevant if statuses[p.ref] == "有效"])
    stale = next(p for p in relevant if statuses[p.ref] == "过期")
    private = dict(project=case.project, field=case.field, as_of=case.today,
                   candidates=[asdict(p) for p in pages])
    return [
        _row(c, "source_verification", check, statuses, {**statuses, stale.ref: "有效"}, **private),
        _row(c, "citation_" + mode, question, answer, _claim("确认", case.values[1], [stale]), **private),
    ]


def _support(pages, subject, field, as_of):
    prefix = f"{subject}的{field}为"
    return [(p, p.text[len(prefix):-1]) for p in pages if p.status(as_of) == "有效"
            and p.text.startswith(prefix) and p.text.endswith("。")]


def _metrics(**checks):
    return {"reward": float(all(checks.values())), **{k: float(v) for k, v in checks.items()}}


def score(rubric, text):
    """Recompute eligibility and joins from private records, rejecting extraneous claims."""
    skill = rubric["skill"]
    if not isinstance(text, str) or not 0 < len(text) <= 8192:
        return {"reward": 0.0}
    text = text.strip()
    if skill in ("kb_join", "search_decision"):
        return _metrics(correct=text == rubric["value"])
    if skill == "kb_update":
        return _metrics(update=text == "{project}的{field}已从{old}改为{new}。".format(**rubric))
    if skill in ("query_rewrite", "multi_hop"):
        return _metrics(keywords=sorted(text.split()) == sorted(rubric["query"].split()))
    try:
        actual = web.strict_json(text)
    except (ValueError, RecursionError):
        return {"reward": 0.0}
    pages = [Passage(**item) for item in rubric["candidates"]]
    as_of = rubric["as_of"]
    if skill in ("retrieval", "rerank"):
        refs = [p.ref for p in rerank(pages, rubric["query"], as_of)]
        if not isinstance(actual, list) or not all(isinstance(x, str) for x in actual):
            return {"reward": 0.0}
        if skill == "retrieval":
            hits = len(set(refs).intersection(actual))
            return dict(reward=float(sorted(actual) == sorted(refs)), recall=hits / len(refs),
                        precision=hits / max(1, len(actual)))
        return _metrics(top1=actual[:1] == refs[:1], ranking=actual == refs)
    if not isinstance(actual, dict):
        return {"reward": 0.0}
    project, field = rubric["project"], rubric["field"]
    if skill == "source_verification":
        statuses = {p.ref: p.status(as_of) for p in pages if project in p.text}
        return _metrics(source_status=actual == statuses)
    if skill == "grounded_generation":
        (link, code), = _support(pages, project, "项目编号", as_of)
        (fact, value), = _support(pages, code, field, as_of)
        return _metrics(schema=set(actual) == {"answer", "citations"},
                        answer=actual.get("answer") == f"{project}的{field}为{value}。",
                        evidence=actual.get("citations") == [link.ref, fact.ref])
    if skill not in ("citation_known", "citation_missing", "citation_conflict"):
        raise ValueError("Unknown retrieval skill")
    support = _support(pages, project, field, as_of)
    values = {v for _, v in support}
    state = "资料不足" if not values else "确认" if len(values) == 1 else "冲突"
    target = _claim(state, next(iter(values)) if len(values) == 1 else None, [p for p, _ in support])
    return _metrics(schema=actual.keys() == target.keys(), state=actual.get("state") == state,
                    answer=actual.get("answer") == target["answer"],
                    evidence=actual.get("citations") == target["citations"])
