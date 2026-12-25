"""Counterfactual readings and four-level style contrasts, with private labels."""
from datetime import date, timedelta
import re
from string import ascii_uppercase

from data.capability_tasks import digest
from ..prompt_io import dump

MATERIALS = ("paragraph", "cross_paragraph", "cross_document", "table", "citation", "conflict", "unknown")
FIELDS = ("年龄", "地点", "日期", "负责人", "关系")
LEVELS = ("正常", "简洁", "精炼", "极简")


def evidence(c):
    kind = c.variant(MATERIALS)
    field = FIELDS[(c.index + c.index // len(MATERIALS)) % len(FIELDS)]
    rng = c.rng
    a, b, x, y = c.names(4)
    dates = [(date(2019, 1, 1) + timedelta(days=i)).isoformat() for i in rng.sample(range(4000), 2)]
    locations = rng.sample(("西湖", "上海", "海滨", "书店", "杭州", "南山", "西安", "画室"), 2)
    relation = rng.sample(("老师", "同事", "朋友", "邻居", "搭档"), 2)
    values = {"年龄": list(map(str, rng.sample(range(18, 90), 2))), "地点": locations,
              "日期": dates, "负责人": [x, y], "关系": relation}[field]
    question = {"年龄": f"{a}几岁？只取数字。", "地点": f"{a}的活动地点在哪？",
                "日期": f"{a}的活动日期是哪天？", "负责人": f"谁负责{a}的活动？",
                "关系": f"{b}是{a}的什么人？"}[field]
    if field == "关系":
        field = f"与{b}的关系"
        question = f"{a}是{b}的什么人？"
    ids = rng.sample(ascii_uppercase, 4)
    key = "P" + str(rng.randint(1000, 9999))
    link = kind in {"cross_paragraph", "cross_document"}
    use_citations = kind in {"citation", "cross_document", "conflict", "unknown"}
    extra = f"{x}的活动编号为D{rng.randint(100, 999)}，签到点为{c.site()}。"
    order = rng.sample(range(3), 3)
    group = []
    for value in values[:1] if kind in {"conflict", "unknown"} else values:
        passages = []
        if link:
            passages.append((ids[0], f"{a}的唯一登记号为{key}。", True))
            passages.append((ids[1], f"登记号{key}的档案记载，{field}为{value}。", True))
        elif kind == "table":
            passages.append((ids[0], f"姓名|{field}\n{a}|{value}\n{y}|{values[1] if value == values[0] else values[0]}", True))
        elif kind == "unknown":
            passages.append((ids[0], f"{a}的唯一登记号为{key}。", False))
        else:
            passages.append((ids[0], f"{a}的档案中，{field}为{value}。", True))
            if kind == "conflict":
                passages.append((ids[1], f"{a}的同一项档案中，{field}为{values[1]}。", True))
        if kind != "paragraph" or c.level >= 3:
            passages.append((ids[2], extra, False))
        passages = [passages[i] for i in order if i < len(passages)]
        multiple = kind in {"cross_document", "conflict", "citation", "unknown"}
        documents = []
        for label, text, _ in passages:
            if not documents or multiple:
                documents.append({"source_id": f"资料{len(documents)+1}", "paragraphs": []})
            documents[-1]["paragraphs"].append({"label": label, "text": text})
        separator = "" if kind == "paragraph" else "\n\n"
        context = "\n\n".join(doc["source_id"] + "\n" + separator.join(
            f"[{p['label']}] {p['text']}" for p in doc["paragraphs"]) for doc in documents)
        supporting = sorted(label for label, _, relevant in passages if relevant)
        answer = {"unknown": "资料不足", "conflict": "资料冲突"}.get(kind, value)
        guard = "仅依据下列材料，不使用外部知识。无法确定写资料不足，同一字段的值互相矛盾写资料冲突。"
        if use_citations:
            spec = "仅输出JSON对象，answer为原值字符串，evidence为依据段的字母数组，升序排列，冲突列双方，不足填空数组。"
            reply = dump(dict(answer=answer, evidence=supporting))
        else:
            spec = "只写原值，不加引号。"
            reply = answer
        row = c.row(kind, f"{guard}\n{context}\n{question}{spec}", reply,
                    "json" if use_citations else "exact", context=context,
                    documents=documents, evidence=supporting, source_id=digest(documents),
                    answerable=kind not in {"unknown", "conflict"}, field=field, holdout=["entity"])
        row.update(question=question, answer=answer)
        group.append(row)
    return group


def style(c, *, style_id="notice", verbosity_level=None, conditional_embedding=False, prompt_control=True):
    if style_id not in ("notice", "memo") or type(prompt_control) is not bool or type(conditional_embedding) is not bool:
        raise ValueError("Expected style_id notice/memo and boolean control switches")
    if not prompt_control and not conditional_embedding:
        raise ValueError("Style pairs require an observable control signal")
    if verbosity_level is not None and (type(verbosity_level) is not int or not 0 <= verbosity_level <= 3):
        raise ValueError("verbosity_level must be null or 0..3")
    person, = c.names(1)
    site = c.site()
    n, _ = c.values()
    when = c.rng.choice(("周五", "明天", "下周一", "后天"))
    condition = c.rng.choice(("天气晴朗", "场地开放", "活动获批", "车辆到位"))
    neg = c.rng.choice(("不", ""))
    verb = c.rng.choice(("发放", "领取", "整理", "清点"))
    obj = c.rng.choice(("讲义", "问卷", "海报", "画册"))
    clause = f"{person}{when}{neg}在{site}{verb}{n}份{obj}"
    variants = [
        f"按照目前的安排，如果{condition}的话，那么{clause}。",
        f"如果{condition}的话，那么{clause}。",
        f"如果{condition}，则{clause}。",
        f"若{condition}，{clause}。",
    ]
    slots = dict(subject=person, predicate=verb, object=obj, time=when, place=site,
                 condition=condition, negation=neg, quantity=str(n), entity=person)
    fixed = [person, when, site, verb, f"{n}份{obj}", condition]
    request = "改写这份通知" if style_id == "notice" else "整理这份备忘"
    group = []
    for level, text in enumerate(variants):
        if verbosity_level is not None and level != verbosity_level:
            continue
        # The native conditional table reads the numeric prefix, never a hidden label.
        prefix = f"精简等级 {level}，"
        intent = f"按{LEVELS[level]}档" if prompt_control else ""
        prompt = f"{prefix}{intent}{request}。保留原人物、条件、时间、地点、动作、对象、数量和肯否关系。\n{variants[0]}"
        row = c.row(LEVELS[level], prompt, text, "review", source=variants[0], style_id=style_id,
                    verbosity_level=level, control_level=level, conditional_embedding=conditional_embedding,
                    prompt_control=prompt_control, subject=person, protected=fixed, numbers=[str(n)],
                    negations=[neg] if neg else [], slots=slots, variants=variants, holdout=["entity"])
        row.update(style_metrics(row, text))
        group.append(row)
    return group


def style_metrics(row, text):
    """Closed grammar certifies only the known renderings. Free paraphrases need review."""
    missing = [x for x in row["protected"] if x not in text]
    polarity = re.findall(r"不|未|没|无|别|禁止|不得", text)
    quantities = re.findall(r"\d+", text)
    literals = not missing and polarity == row["negations"] and quantities == row["numbers"]
    matching = next((i for i, ref in enumerate(row["variants"]) if ref == text), None)
    return dict(compression_ratio=1 - len(text) / len(row["source"]),
                fact_consistency=True if matching is not None else "UNKNOWN",
                literals_retained=literals, missing_literals=missing,
                matched_style_level=matching, style_match=matching == row["verbosity_level"])
