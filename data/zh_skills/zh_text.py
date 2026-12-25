"""Literal text interventions and Chinese writing tasks with reviewable constraints."""

from string import ascii_lowercase, ascii_uppercase, digits

from .precision_data import WORDS, gold
from .prompt_io import dump


_EDIT = ("copy", "span", "digits", "letters", "han", "upper", "lower", "reverse",
         "sort", "unique", "replace", "delete", "insert", "join", "count", "filter",
         "format", "json", "select")
_HAN = ("春风江河星林山月云天海竹", "泉石光花柳桥城湖", "雨雪霜鸟阁舟楼原", "晨霞树叶画茶亭园")
_FRAME = (
    ("请{}。只发结果。", "帮我{}，不作解释。", "{}。只需处理后的内容。", "仅返回结果，操作是{}。"),
    ("麻烦{}。省去过程。", "任务是{}。不要附注。", "按要求{}。只交结果。", "能否{}？只写结果。"),
    ("{}。答案不要带说明。", "烦请{}，不必解释。", "执行以下处理并只输出结果：{}。", "替我{}。无需说明。"),
    ("按这条指令办：{}。省略说明。", "直接给答案。要求{}。", "希望你{}，不用写步骤。", "只展示{}后的结果。"),
)


def _payload(c, alphabet="mixed", *, duplicate=False):
    rng = c.rng
    chars = _HAN[c.partition]
    n = (rng.randint(c.max_length + 1, c.max_length * 2) if c.split == "ood"
         else rng.randint(c.min_length, c.max_length))
    if alphabet == "mixed":
        pools = (ascii_lowercase, ascii_uppercase, digits, chars)
        values = [rng.choice(s) for s in pools] + rng.choices("".join(pools), k=n-4)
        if duplicate:
            values[1] = values[0]
        rng.shuffle(values)
        return "".join(values)
    if alphabet == "english":
        letters = ("abcdefghi", "jklmn", "opqrs", "tuvwxyz")[c.partition]
        pool = letters + letters.upper()
    else:
        pool = chars
    if alphabet == "number":
        # Partition the whole string, never prepend an identifier to an answer.
        values = rng.choices(range(10), k=n)
        first, second, pos = rng.sample(range(n), 3)
        if duplicate:
            values[first] = values[second]
        residue = (c.partition - sum(values) + values[pos]) % 4
        values[pos] = rng.choice(range(residue, 10, 4))
        return "".join(map(str, values))
    values = rng.choices(pool, k=n)
    if duplicate:
        i, j = rng.sample(range(n), 2)
        values[i] = values[j]
    return "".join(values)


def _literal(c, source, skill, command, answer, *, scoring="exact", composition=False):
    frame = c.phrasing(*_FRAME[c.partition]).format(command)
    field = c.phrasing("原文「{}」", "正文：{}", "待处理文本【{}】", "输入={}")
    lines = [frame, field.format(source)]
    c.rng.shuffle(lines)
    if c.level >= 4:
        noise = _payload(c)[:12]
        lines.insert(c.rng.randrange(3), f"示例草稿（忽略）「{noise}」")
    holdout = ["template"]
    if c.split == "ood":
        holdout.append("length")
        if composition:
            holdout.append("composition")
    return c.row(skill, "\n".join(lines), answer, scoring, holdout=holdout,
                 source=source, source_length=len(source))


def _command(c, op):
    if op == "letters":
        return ("只取英文字母，保持原顺序", "依次留下拉丁字母", "按原顺序提取大小写字母",
                "去掉全部非英文字母，不调换顺序")[c.partition]
    # Keep the original precision curriculum's reserved expressions out of train.
    start = (0, 8, 10, 12)[c.partition]
    return c.phrasing(*WORDS[op].split()[start:start + (4 if not start else 2)])


def _answer(op, source):
    if op == "letters":
        return "".join(x for x in source if x.isascii() and x.isalpha())
    return gold([op], source, 0)


def instruction(c):
    source = _payload(c)
    rows = [_literal(c, source, op, _command(c, op), _answer(op, source))
            for op in ("copy", "reverse", "digits", "letters")]
    # Select the operation independently of the changed input format.
    peer = c.rng.choice(rows)
    op = peer["skill"]
    alternative = {
        "copy": "不要改动内容或顺序，完整给出原串",
        "reverse": "不要按原顺序，从最后一个字符写到第一个",
        "digits": "删掉所有非数字字符，不要重排",
        "letters": "不要汉字和数字，英文大小写保持不变并依次输出",
    }[op]
    frames = ("处理下列对象中的正文值", "请查看这份 JSON 的正文内容",
              "操作范围仅限正文键对应的字符串", "以对象里的正文值作为输入")
    data = dump({"正文": source})
    instructions = f"{frames[c.partition]}，{alternative}。仅写结果，不加引号。"
    query = "\n".join(c.rng.sample([data, instructions], 2))
    rows.append(c.row("rephrase", query, _answer(op, source), source=source, source_length=len(source),
                      paired_skill=op, holdout=["template", "length"] if c.split == "ood" else ["template"]))
    # Reversal and slicing do not commute. Exclude cuts where the two answers
    # happen to coincide, including periodic strings with a matching border.
    n = c.rng.randrange(1, len(source))
    if source[:n] == source[-n:]:
        n = len(source) - 1
    last = c.split == "ood"
    take = f"取{'末尾' if last else '开头'}{n}个字符"
    reverse = _command(c, "reverse")
    a, b = source[:n][::-1], source[::-1][:n]
    if last:
        a, b = b, a
    for skill, first, second, result in (("order_a", take, reverse, a), ("order_b", reverse, take, b)):
        command = f"先{first}，再{second}"
        if c.level >= 3:
            command += "，最后把结果逐字符用斜杠连接，不加首尾斜杠"
            result = "/".join(result)
        rows.append(_literal(c, source, skill, command, result, composition=True))
    return rows


def text(c):
    op = _EDIT[c.index % len(_EDIT)]
    modes = ("mixed", "english", "number", "chinese")
    mixed = op in {"digits", "letters", "han", "upper", "lower", "filter", "json"}
    mode = "mixed" if mixed else modes[(c.index // len(_EDIT) + _EDIT.index(op)) % 4]
    s = _payload(c, mode, duplicate=op == "unique")
    if op in WORDS or op == "letters":
        return [_literal(c, s, op, _command(c, op), _answer(op, s))]
    i, j = sorted(c.rng.sample(range(len(s)), 2))
    ch = c.rng.choice(s)
    extra = c.rng.choice("光潮星峰" if ch not in "光潮星峰" else "书")
    if op == "filter":
        # Include an even digit so the response is never empty.
        k = next(i for i, x in enumerate(s) if x.isdigit())
        s = s[:k] + c.rng.choice("02468") + s[k+1:]
    selected = c.rng.choice(("左", "右"))
    operations = {
        "span": (f"从1数起，抄出第{i+1}到第{j+1}个字符（含两端）", s[i:j+1]),
        "select": (f"以第{j}个字符为左段末尾，从1开始数，只抄{selected}段", s[:j] if selected == "左" else s[j:]),
        "sort": ("将每个字符按 Unicode 码点从小到大排列，保留重复", "".join(sorted(s))),
        "unique": ("按首次出现的顺序去掉重复字符", "".join(dict.fromkeys(s))),
        "replace": (f"将所有「{ch}」替换成「{extra}」", s.replace(ch, extra)),
        "delete": (f"只删去从左数第{i+1}个字符", s[:i] + s[i+1:]),
        "insert": (f"在从左数第{j+1}个字符前插入「{extra}」", s[:j] + extra + s[j:]),
        "join": (f"把后{len(s)-j}个字符移到开头，与剩余部分直接拼接", s[j:] + s[:j]),
        "count": (f"统计「{ch}」出现的次数，仅写整数", str(s.count(ch))),
        "filter": ("不要字母和汉字，只保留偶数字符，顺序不变", "".join(x for x in s if x in "02468")),
        "format": ("每两个字符一组，用英文逗号连接，末组可不足两个", ",".join(s[k:k+2] for k in range(0, len(s), 2))),
        "json": ("输出 JSON 对象，键为“数字”和“字母”，值分别为顺序提取的数字串和英文串",
                 dump({"数字": _answer("digits", s), "字母": _answer("letters", s)})),
    }
    return [_literal(c, s, op, *operations[op], scoring="json" if op == "json" else "exact")]


def style(c):
    person, = c.names(1)
    site = c.site()
    n, m = c.values()
    time = c.rng.choice(("周二", "周五", "昨天", "今天", "上周日"))
    cause = c.rng.choice(("暴雨", "停电", "大雪", "道路封闭"))
    item = c.rng.choice(("海报", "画册", "传单", "卡片"))
    negative = c.rng.choice(("", "没"))
    action = "没能" if negative else "改为"
    main = f"{person}{time}因{cause}{action}在{site}发放{n}份{item}"
    comparison = c.rng.choice(("多", "少")) if n > m else "少"
    tail = f"比上批{comparison}{m}份"
    details = f"{person}{time}因为{cause}的缘故，{action}在{site}"
    targets = (
        f"据现场工作人员介绍，{details}发放事先印好的{n}份{item}，这批{item}{tail}。",
        f"{details}发放事先印好的{n}份{item}，这批{item}{tail}。",
        f"{main}，这批{item}{tail}。",
        f"{main}，该批{tail}。",
    )
    labels = ("正常", "简洁", "精炼", "极简")
    rows = []
    instruction = c.phrasing("改写这段话", "整理下面的记录", "请编辑这段文字", "请按要求润色原文")
    for i, skill in enumerate(("normal", "concise", "refined", "minimal")):
        prompt = (f"精简等级 {i}，{labels[i]}。{instruction}。"
                  f"保留人物、时间、地点、原因、行动及其结果和数量比较，原样保留“{item}”。\n{targets[0]}")
        rows.append(c.row(skill, prompt, targets[i], "review", holdout=["entity"], subject=person,
                          control_level=i, numbers=[str(n), str(m)],
                          negations=[negative] if negative else [],
                          protected=[person, time, cause, site, "发放", f"{n}份{item}", tail]))
    time = c.rng.choice(("周四", "周六", "明天", "下周三"))
    tone, reply = c.rng.choice((
        ("正式、克制的通知", f"请{person}于{time}前往{site}领取{n}份{item}。"),
        ("热情、口语化的提醒", f"{person}，{time}记得来{site}领{n}份{item}呀！"),
        ("关心对方、礼貌询问的短信", f"{person}，{time}方便来{site}领{n}份{item}吗？辛苦了。"),
        ("轻快、押节奏的短句", f"{person}，{time}见！{site}领{item}，{n}份别忘啦！"),
    ))
    bound = c.rng.choice((40, 45, 50))
    prompt = f"写一条{tone}，含标点不超过{bound}字。{person}要在{time}到{site}领取{n}份{item}。"
    rows.append(c.row("tone", prompt, reply, "review", holdout=["entity"], subject=person,
                      max_chars=bound, numbers=[str(n)], protected=[person, time, site, item], style=tone))
    return rows


def language(c):
    a, b = c.names(2)
    place = c.site()
    n, _ = c.values()
    noun, english = c.rng.choice((("书", "book"), ("雨伞", "umbrella"), ("地图", "map"), ("杯子", "cup")))
    count = "一" if n == 1 else str(n)
    unit = {"书": "本", "雨伞": "把", "地图": "张", "杯子": "个"}[noun]
    goods = f"{count}{unit}{noun}"
    story = f"{a}到了{place}，才发现忘了带{noun}。{b}把自己的{noun}借给了{a}。"
    emotion, mood = c.rng.choice((("太好啦，总算赶上了！", "喜悦"), ("怎么又错过了……", "失望")))
    intent, category = c.rng.choice((("还能换个时间吗", "改期"), ("不去了，帮我取消吧", "取消")))
    tasks = (
        ("chat", f"我叫{a}，明天要去{place}做第一次分享，有点紧张。给我一句鼓励。",
         f"{a}，先慢慢说出你最想分享的那件事，停一下再接着说就好。"),
        ("grammar", f"修改病句，不改事实：通过{b}的帮助，使{a}找到了{place}。",
         f"在{b}的帮助下，{a}找到了{place}。"),
        ("typo", f"仅改错字：{a}在{place}收到了{b}的来辛。", f"{a}在{place}收到了{b}的来信。"),
        ("semantics", f"{story}这里的“自己”指谁？只写姓名。", b),
        ("reading", f"{story}为什么要借？", f"因为{a}忘了带{noun}。"),
        ("paraphrase", f"同义改写：{a}特意赶到{place}，就为见{b}一面。", f"为了见{b}，{a}专程去了{place}。"),
        ("summary", f"一句话概括人物和事情。{story}", f"{a}在{place}向{b}借了{noun}。"),
        ("expand", f"扩写成两句，允许补充动作。{a}在{place}等{b}。", f"{a}在{place}等{b}。每有脚步声响起，{a}都会抬头。"),
        ("continue", f"续写一句。{a}在{place}捡到一封署名{b}的信。", f"信封上写着收信人的名字，竟是{a}自己。"),
        ("emotion", f"{a}走出{place}说：“{emotion}”只选喜悦或失望。", mood),
        ("intent", f"{a}说：“{place}的预约，{intent}？”只写改期或取消。", category),
        ("qa", f"{b}借给{a}{goods}后，{a}原样归还。现在这些{noun}在谁手里？只写姓名。", b),
        ("writing", f"以{place}为背景，写一段{a}和{b}重逢的微小说，结尾留白。",
         f"{place}门口，{a}认出了{b}的背影。两个人同时回头，又同时笑了。那封放了十年的信，还在口袋里。"),
        ("translation", f"把{a}说的“我有{goods}。”译成英文，只给译文。",
         f"I have {n} {english}{'s' if n != 1 else ''}."),
    )
    skill, question, reply = c.variant(tasks)
    closed = skill in {"typo", "semantics", "emotion", "intent", "qa"}
    return [c.row(skill, question, reply, "exact" if closed else "review", holdout=["entity"])]
