"""Additional literal, tabular and compositional tasks on the existing Scenario."""
from dataclasses import replace
from datetime import date, timedelta
from string import ascii_letters, digits

from data.capability_tasks import operation_result
from .. import zh_text
from ..prompt_io import dump


def payload(c, mode="mixed"):
    rng = c.rng
    han = ("松江石柳湖竹亭风", "白纸星河云山林芽", "晴帆清溪鱼花叶晨", "墨蓝金雨树海茶虹")[c.partition]
    pools = {"english": [ascii_letters], "digits": [digits], "chinese": [han],
             "mixed": [ascii_letters, digits, han]}
    chars = [rng.choice(p) for p in pools[mode]]
    chars.extend(rng.choices("".join(pools[mode]), k=rng.randint(c.min_length, c.max_length) - len(chars)))
    rng.shuffle(chars)
    return "".join(chars)


def copy_text(c):
    mode = c.variant(("english", "digits", "chinese", "mixed", "field", "lines"))
    value = payload(c, mode if mode not in {"field", "lines"} else "mixed")
    prompt = "请逐字符照抄下一行，不加引号。\n" + value
    if mode == "field":
        key = c.rng.choice(("编号", "内容"))
        obj = {"编号": payload(c), "内容": payload(c)}
        value = obj[key]
        prompt = f"只抄写“{key}”字段的值，保留原样，不加引号。\n{dump(obj)}"
    elif mode == "lines":
        value = "\n".join([value, *(payload(c) for _ in range(c.level))])
        prompt = "原样输出下方全部文本，保留换行。\n" + value
    return [c.row(mode, prompt, value, source=value)]


def edit(c):
    # Reuse the existing split-specific literal commands and reference functions.
    op = c.variant(("upper", "lower", "reverse", "sort", "unique", "replace",
                    "delete", "insert", "join", "count", "find"))
    if op != "find":
        return zh_text.text(replace(c, index=zh_text._EDIT.index(op)))
    value = payload(c)
    start = c.rng.randrange(len(value) - 1)
    part = value[start:start + c.rng.randint(2, 4)]
    prompt = f"从0开始计数，子串「{part}」首次出现的位置是多少？只写整数。\n{value}"
    return [c.row(op, prompt, str(value.index(part)), source=value)]


def records(c):
    rng = c.rng
    n, m = c.values()
    day = date(2020, 1, 1) + timedelta(days=rng.randrange(3600))
    person, = c.names(1)
    return {
        "姓名": person, "地点": c.site(), "数量": str(n), "金额": f"{m}.{rng.randrange(100):02d}",
        "日期": day.isoformat(), "时间": f"{rng.randrange(24):02d}:{rng.randrange(60):02d}",
        "单位": rng.choice(("册", "袋", "件", "盒", "份")), "编号": "T" + str(rng.randint(10000, 99999)),
        "关键词": rng.choice(("户外", "夏令营", "午餐", "活动", "会议", "会展")),
    }


def table(row, sep="|"):
    return sep.join(row) + "\n" + sep.join(row.values())


def extract(c):
    data = records(c)
    field = c.variant(tuple(data))
    data = dict(c.rng.sample(list(data.items()), k=len(data)))
    kind = c.rng.choice(("json", "table", "text"))
    content = {"json": dump(data), "table": table(data),
               "text": "，".join(f"{k}为{v}" for k, v in data.items())}[kind]
    return [c.row(f"{kind}_{field}", f"提取{field}。只写原值，不加引号。\n{content}",
                  data[field], source=data, field=field)]


def convert(c):
    data = records(c)
    obj = {k: data[k] for k in c.rng.sample(list(data), c.level + 1)}
    txt = "；".join(f"{k}={v}" for k, v in obj.items())
    keys = "、".join(obj)
    vals = list(obj.values())
    mapping = {
        "text_json": ("将键值对转成JSON对象，值均为字符串。", txt, dump(obj), "json"),
        "json_text": ("按原键顺序写成键=值，相邻项用中文分号分隔，不加引号。", dump(obj), txt, "exact"),
        "table_json": ("将竖线表格的这条数据转成JSON对象，值均为字符串。", table(obj), dump(obj), "json"),
        "json_csv": ("按输入顺序转成含表头的两行CSV，英文逗号分隔，不加引号。", dump(obj), table(obj, ","), "exact"),
        "list": ("只取值，按原顺序用斜杠连接，不加引号。", dump(vals), "/".join(vals), "exact"),
        "fixed": (f"按{keys}的顺序拼接各值，用下划线连接。", dump(data), "_".join(vals), "exact"),
        "fields": (f"仅保留{keys}，以JSON对象输出。", dump(data), dump(obj), "json"),
    }
    skill = c.variant(tuple(mapping))
    cmd, src, tgt, metric = mapping[skill]
    return [c.row(skill, cmd + "\n" + src, tgt, metric, source=obj)]


def grammar(c):
    a, b = c.names(2)
    verb = c.rng.choice(("清点", "收集", "整理", "运送"))
    thing = c.rng.choice(("图册", "明信片", "模型", "纸箱"))
    n, m = c.values()
    site = c.site()
    statement = f"{a}{verb}了{thing}。"
    choices = {
        "subject": (statement + "主语是谁？", a),
        "predicate": (statement + "谓语中的动词是什么？", verb),
        "object": (statement + "宾语是什么？", thing),
        "anaphora": (f"{a}请{b}把自己的{thing}交上来。按{thing}属于受托人的理解，“自己”指谁？", b),
        "negation": (f"{a}没有{verb}{thing}，{b}做了。谁没做？", a),
        "quantity": (f"{a}和{b}分别领到{n}份和{m}份{thing}。共几份？只写数字。", str(n+m)),
        "comparison": (f"{a}有{n}份{thing}，{b}有{m}份。谁的更多？", a if n > m else b),
        "attribute": (f"{a}去{site}了，{b}去北山了。{a}去哪里了？", site),
        "cause": (f"因为下雨，{a}取消了到{site}的行程。取消的原因是什么？", "下雨"),
        "time_order": (f"{b}比{a}晚到{site}。谁先到？", a),
    }
    skill = c.variant(tuple(choices))
    prompt, answer = choices[skill]
    return [c.row(skill, prompt + "只写答案，不加标点。", answer)]


def constraints(c):
    value = payload(c)
    n = c.rng.randrange(2, len(value))
    even = len(value) % 2 == 0
    variants = {
        "positive": ("逐字符反转", value[::-1]),
        "negative": ("删除数字，不要改变其他字符的顺序和大小写", "".join(ch for ch in value if not ch.isdigit())),
        "condition": ("字符数为偶数则转大写，否则反转", value.upper() if even else value[::-1]),
        "length": (f"只写开头的{n}个字符，长度严格为{n}", value[:n]),
        "constraints": (f"先取末尾{n}个字符，再转小写，然后反转，用一对英文方括号包住结果",
                        f"[{value[-n:].lower()[::-1]}]"),
    }
    key = c.variant(tuple(variants))
    command, answer = variants[key]
    return [c.row(key, command + "。仅写答案，禁止附加解释。\n" + value, answer, source=value)]


def compose(c):
    names = c.names(2 + c.level)
    rows = [dict(姓名=k, 件数=c.rng.randint(c.min_value, c.max_value)) for k in names]
    amounts = [r["件数"] for r in rows]
    threshold = c.rng.choice(amounts)
    selected = [r for r in rows if r["件数"] >= threshold]
    mode = c.variant(("extract_reverse", "extract_sort", "filter", "sum", "sum_json"))
    if mode == "extract_reverse":
        text = payload(c)
        return [c.row(mode, "只提取数字，按出现顺序拼接后反转，不去掉前导零。\n" + text,
                      operation_result(text, ("extract", "reverse"), 0), source=text)]
    asks = {
        "extract_sort": ("提取全部件数，按数值升序用逗号连接，保留重复。", ",".join(map(str, sorted(amounts)))),
        "filter": (f"筛出件数至少{threshold}的人，姓名按原顺序用英文逗号连接。",
                   ",".join(r["姓名"] for r in selected)),
        "sum": ("计算件数总和。", str(sum(amounts))),
        "sum_json": (f"只统计件数至少{threshold}的人，用JSON对象给出人数和总件数，值为整数。",
                     dump({"人数": len(selected), "总件数": sum(r["件数"] for r in selected)})),
    }
    prompt, result = asks[mode]
    return [c.row(mode, prompt + "只写结果。\n" + dump(rows), result,
                  "json" if mode == "sum_json" else "exact", source=rows)]
