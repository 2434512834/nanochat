"""Closed scheduling, procurement and period reports for Chinese post-training.

Only facts, the requested operation and any user-supplied draft go in the
private rubric. Rebuild the solution for each scoring call, including the
evidence labels. Never execute expressions supplied by a candidate.
"""

from decimal import Decimal, localcontext
from statistics import median
from string import ascii_uppercase

from nanochat.training_routes.admission import parse_training_row
from .prompt_io import dump
from .specialists.math import fixed


_VENDORS = "甲乙丙丁"
_ROUTE = (
    '仅给紧凑JSON，无空白，首字段为"mode"。查单条记录用"direct"，跨记录计算用"deep"。'
    'evidence按升序列出所有且仅有所需的记录字母。'
    'answer用字符串。信息足够时stop为true，否则为false。'
)
_PROTOCOL = (_ROUTE + "steps查值时为空数组，计算时按甲乙丙丁顺序为每家列出[箱数,含运费总价]，"
             "只列题中商家，数值用整数，无法算出的项填null。")


def _decision(facts):
    offers = facts["offers"]
    if facts["lookup"] is not None:
        label, size, _, _ = offers[facts["lookup"]]
        return dict(mode="direct", steps=[], evidence=[label], answer=str(size), stop=True)
    steps = []
    evidence = [facts["request"]]
    missing = None
    for i, (label, size, price, fee) in enumerate(offers):
        evidence.append(label)
        count = (facts["quantity"] + size - 1) // size
        if fee is None:
            if missing is not None:
                raise ValueError("Only one quote may lack a delivery fee")
            missing = _VENDORS[i]
        steps.append([count, None if fee is None else count * price + fee])
    if missing is None:
        winner = min(range(len(steps)), key=lambda i: steps[i][1])
        answer = f"{_VENDORS[winner]},{steps[winner][1]}"
    else:
        answer = f"缺{missing}运费"
    result = dict(mode="deep", steps=steps, evidence=sorted(evidence), answer=answer, stop=missing is None)
    if "draft" in facts:
        mismatches = [i for i, (entry, truth) in enumerate(zip(facts["draft"], steps, strict=True), 1)
                      if entry != truth]
        if not mismatches:
            raise ValueError("An error-location task needs a faulty draft")
        result["error"] = mismatches[0]
    return result


def _quotes(c, *, route):
    owner, = c.names(1)
    quantity, previous = c.values()
    count = 2 + (c.level >= 3) + (c.level == 5)
    request, archive, *labels = c.rng.sample(ascii_uppercase, count + 2)
    # The expensive question can be underspecified while the lookup on the
    # very same context is still answerable. Keep these two in one group.
    missing = c.rng.randrange(count) if route and c.index % 2 else None
    offers = []
    records = [f"[{request}] {owner}本次至少要买{quantity}件。",
               f"[{archive}] {owner}上批买了{previous}件。"]
    for i, label in enumerate(labels):
        size = c.rng.randint(2, 24)
        price = c.values()[0]
        fee = None if i == missing else c.rng.randint(0, 40)
        offers.append([label, size, price, fee])
        shipping = "待确认" if fee is None else f"{fee}元"
        records.append(f"[{label}] {_VENDORS[i]}每箱{size}件，每箱{price}元，整单运费{shipping}。")
    c.rng.shuffle(records)
    header = "请按需选择答题方式。" if route else "请审核采购方案。"
    context = header + "\n" + "\n".join(records) + "\n"
    facts = dict(kind="quotes", offers=offers, request=request, quantity=quantity, lookup=None)
    rows = []
    if route:
        index = c.rng.randrange(count)
        lookup = dict(facts, lookup=index)
        question = context + f"{_VENDORS[index]}每箱几件？answer只写数字。" + _PROTOCOL
        reply = _decision(lookup)
        rows.append(c.row("direct_lookup", question, dump(reply), "rubric", rubric=lookup,
                          rejected=dump(dict(reply, mode="deep")), holdout=["entity"]))

    question = (context + "只能向一家整箱订货，逐家计算满足本次需求的最低总价。"
                "answer写最便宜的商家和总价，以英文逗号连接，同价按甲乙丙丁顺序优先。"
                "若不能算全，改写缺失项（如缺甲运费）。" + _PROTOCOL)
    skill = "request_missing" if missing is not None else "compare_quotes"
    if not route and c.index % 2:
        skill = "repair_quote"
        draft = _decision(facts)["steps"]
        bad = c.rng.randrange(count)
        # Both an incorrect number of boxes and a mistaken delivery charge
        # can change the best option. The draft is never an assistant label.
        if c.rng.randrange(2):
            draft[bad][0] += 1
            draft[bad][1] += offers[bad][2]
        else:
            draft[bad][1] += 1
        facts["draft"] = draft
        question += f"待核草稿为{dump(draft)}。请修正，另加error字段写首个出错商家的序号，从1开始。"
    reply = _decision(facts)
    if missing is not None:
        rejected = dict(reply, stop=True)
    elif "draft" in facts:
        rejected = dict(reply, steps=facts["draft"])
    elif c.index % 4 == 0:
        rejected = dict(reply, evidence=sorted(labels + [archive]))
    else:
        # Correct winner with an incorrect intermediate is still a negative.
        rejected = _decision(facts)
        rejected["steps"][-1][1] += 1
    rows.append(c.row(skill, question, dump(reply), "rubric", rubric=facts, rejected=dump(rejected),
                      holdout=["entity", "composition"] if c.split == "ood" else ["entity"]))
    return rows


def _timeline(facts):
    steps, paths, evidence = [], [], []
    for index, (label, duration, parents) in enumerate(facts["jobs"], 1):
        if any(not 1 <= p < index for p in parents):
            raise ValueError("Each dependency must reference an earlier job")
        start, path = 0, []
        if parents:
            last = max(parents, key=lambda p: (steps[p - 1][1], -p))
            start, path = steps[last - 1][1], paths[last - 1]
        steps.append([start, start + duration])
        paths.append([*path, str(index)])
        evidence.append(label)
    answer = f"{'-'.join(paths[-1])},{steps[-1][1]}"
    return dict(mode="deep", steps=steps, evidence=sorted(evidence), answer=answer, stop=True)


def _schedule(c):
    owner, = c.names(1)
    count = 3 + c.level
    old, *labels = c.rng.sample(ascii_uppercase, count + 1)
    records = [f"[{old}] 上次项目共用{c.values()[0]}小时。"]
    jobs = []
    for i, label in enumerate(labels, 1):
        if i == count:
            # Join all outstanding branches at the final milestone.
            used = {p for _, _, parents in jobs for p in parents}
            parents = sorted(set(range(1, i)) - used)
        elif i <= 2:
            parents = []
        else:
            parents = sorted(c.rng.sample(range(1, i), c.rng.randint(1, 2)))
        duration = c.rng.randint(1, 16)
        jobs.append([label, duration, parents])
        records.append(f"[{label}] 工序{i}用{duration}小时，前置工序为{dump(parents)}。")
    c.rng.shuffle(records)
    question = (f"{owner}的项目在0时开工。各工序可并行，前置工序全部结束后即可开始。\n" +
                "\n".join(records) + "\n请计算最早完工时间。steps按工序号依次列出[最早开始,最早结束]整数对。"
                "从最后一道工序逐级回溯，每次取结束最迟的前置工序，并列取编号较小者。"
                "answer写正序路径（编号用-连接）和完工时刻，中间用英文逗号连接。" + _ROUTE)
    facts = dict(kind="schedule", jobs=jobs)
    reply = _timeline(facts)
    # Serial execution is feasible, but wastes time on the first two branches.
    serial, elapsed = [], 0
    for _, duration, _ in jobs:
        serial.append([elapsed, elapsed + duration])
        elapsed += duration
    path = "-".join(map(str, range(1, count + 1)))
    rejected = dict(reply, steps=serial, answer=f"{path},{elapsed}")
    return [c.row("critical_path", question, dump(reply), "rubric", rubric=facts, rejected=dump(rejected),
                  holdout=["entity", "composition"] if c.split == "ood" else ["entity"])]


def deep_reasoning(c):
    return _schedule(c) if c.index % 3 == 2 else _quotes(c, route=False)


def adaptive(c):
    return _quotes(c, route=True)


def _report(facts):
    included = [(name, old, new) for name, old, new, valid in facts["rows"] if valid]
    if not included:
        raise ValueError("Cannot report a period without any valid rows")
    previous = sum(old for _, old, _ in included)
    values = [new for _, _, new in included]
    current, peak = sum(values), max(values)
    trend = "持平" if current == previous else "增长" if current > previous else "下降"
    with localcontext() as ctx:
        ctx.prec = 48
        rate = fixed(Decimal((current - previous) * 100) / previous) + "%" if previous else "不可比"
        return {"采用": [name for name, _, _ in included], "上期": previous, "本期": current,
                "均值": fixed(Decimal(current) / len(values)), "中位数": fixed(median(list(map(Decimal, values)))),
                "环比": rate, "趋势": trend, "最高": [name for name, _, new in included if new == peak]}


def analysis(c):
    names = c.names(c.level + 3)
    rows = []
    skill = c.variant(("period_report", "zero_base", "tied_peak", "flat_period"))
    for i, person in enumerate(names):
        old, new = c.values()
        if skill == "zero_base":
            old = 0
        elif skill == "tied_peak" and i in (0, 1):
            new = c.max_value
        elif skill == "flat_period":
            new = old
        rows.append([person, old, new, i < len(names) - 1])
    c.rng.shuffle(rows)
    table = "\n".join(f"{name},{old},{new},{'有效' if valid else '作废'}" for name, old, new, valid in rows)
    question = ("请按下表生成订单统计报表，剔除作废行。\n负责人,上期订单,本期订单,状态\n" + table +
                "\n只输出JSON。采用和最高分别填有效负责人和本期订单最多的所有有效负责人，均按原表顺序写姓名数组。"
                "上期、本期填各期合计整数。均值、中位数按本期有效行算。环比用两期合计的增量除以上期合计，"
                "带百分号，上期为零写不可比。均值、中位数、环比均用字符串，四舍五入保留两位小数。"
                "趋势按合计变化填增长、持平或下降。")
    facts = dict(kind="period", rows=rows)
    result = _report(facts)
    # Negative examples are complete reports with a realistic inclusion error.
    bad = _report(dict(rows=[[name, old, new, True] for name, old, new, _ in rows]))
    return [c.row(skill, question, dump(result), "rubric", rubric=facts, rejected=dump(bad),
                  holdout=["entity"])]


def _parse(text):
    if not isinstance(text, str) or not 0 < len(text) <= 4096:
        return None
    try:
        value = parse_training_row(text)
        dump(value).encode("utf8")
        return value
    except (ValueError, RecursionError):
        return None


def _score_decision(expected, value, text):
    fields = ["mode", "answer", "stop", "evidence", "process", "efficiency"]
    if "error" in expected:
        fields.append("error")
    if value is None or value.keys() != expected.keys() or dump(value) != text or next(iter(value)) != "mode":
        return dict.fromkeys([*fields, "reward"], 0.)
    metrics = {key: float(dump(value[key]) == dump(expected[key]))
               for key in fields if key not in ("process", "efficiency")}
    steps, truth = value["steps"], expected["steps"]
    bounded = (isinstance(steps, list) and len(steps) == len(truth)
               and all(isinstance(step, list) and len(step) == 2 for step in steps))
    metrics["efficiency"] = float(bounded)
    # Credit a cost or finish time only after its prerequisite is correct.
    metrics["process"] = 0.
    if bounded:
        points = sum((dump(step[0]) == dump(goal[0])) + (dump(step) == dump(goal))
                     for step, goal in zip(steps, truth, strict=True))
        metrics["process"] = points / (2 * len(truth)) if truth else 1.
    gate = metrics["mode"] * metrics["stop"] * metrics["efficiency"] * metrics.get("error", 1.)
    # An empty direct trace is mandatory but carries no positive signal.
    factual = (2 * metrics["answer"] + metrics["evidence"] + (metrics["process"] if truth else 0)) / (
        4 if truth else 3)
    metrics["reward"] = gate * factual
    return metrics


def score(rubric, text):
    value = _parse(text)
    if rubric["kind"] == "quotes":
        return _score_decision(_decision(rubric), value, text)
    if rubric["kind"] == "schedule":
        return _score_decision(_timeline(rubric), value, text)
    if rubric["kind"] != "period":
        raise ValueError("Unknown report or decision rubric")
    expected = _report(rubric)
    groups = dict(evidence=["采用"], totals=["上期", "本期"], statistics=["均值", "中位数"],
                  trend=["环比", "趋势"], peak=["最高"])
    if value is None or value.keys() != expected.keys():
        return dict.fromkeys([*groups, "reward"], 0.)
    metrics = {name: float(all(dump(value[key]) == dump(expected[key]) for key in keys))
               for name, keys in groups.items()}
    metrics["reward"] = sum(metrics.values()) / len(metrics)
    return metrics
