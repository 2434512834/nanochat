"""Additional exact and context-dependent editing tasks."""


def generate(d, p):
    a, b, c, city, site, item, event, _verb, n, m, _t = p

    def put(tags, ask, x, y, **kw):
        d(1, tags, ask + "\n" + x, str(y), True, **kw)

    code = f"Q{n}k{m}"
    text = f"{a}带了{n}份{item}。"
    start = 2 + n % 3
    put(
        "3",
        f"下文按 Unicode 码点从1计数，取第{start}至第{start + 3}个，含两端。",
        text,
        text[start - 1 : start + 3],
    )
    d(
        1,
        "4",
        f"刚才让你记的关于{a}的那句话是什么？原样重复，别加引号。",
        text,
        True,
        history=[f"请记住这句话，下一轮要用。{text}", "好，下一轮可以问我。"],
    )
    put(
        "5",
        f"把所有“{a}”改成“{b}”，其他地方别动。",
        text + f"{a}先走了。",
        text.replace(a, b) + f"{b}先走了。",
    )
    lines = [
        f"{a}到了。",
        f"{b}正在清点{item}。",
        f"{c}负责签到。",
        f"{event}马上开始。",
    ]
    x, y, z, w = lines
    parts = "\n\n".join(lines)
    for tags, cmd, seq in [
        ("2", "只抄第三段。", [z]),
        ("24", "单独摘出第二和第三段，保留段间空行。", [y, z]),
        ("28", "第三段移到最前，段间仍留一空行。", [z, x, y, w]),
        ("30 31", "交换首尾两段，不改段间空行。", [w, y, z, x]),
        (
            "32",
            f"把第二段整体改为“{b}去取钥匙了。”，段间仍空一行。",
            [x, f"{b}去取钥匙了。", z, w],
        ),
        ("33", "只清空第三段的文字，所有换行符都留下。", [x, y, "", w]),
        ("22", "分段抄出，每段之间改用两个斜杠。", lines),
        ("13", "合为一个自然段，去掉所有换行。", lines),
    ]:
        put(
            tags,
            cmd,
            parts,
            ("//" if tags == "22" else "" if tags == "13" else "\n\n").join(seq),
        )
    prose = "".join(lines)
    put("7", f"第二句后插入“{a}笑了。”，不换行。", prose, x + y + f"{a}笑了。" + z + w)
    put("8", f"末尾紧跟编号{code}，只返回新文本。", text, text + code)
    put("9", f"给这一行加前缀“{city}｜”。", text, f"{city}｜" + text)
    put("29", "末句挪到第二句后面，不换行。", prose, x + y + w + z)
    put("21", "每句话单独一行，句号也留下。", prose, "\n".join(lines))
    put("25", "只保留首句和末句，直接拼起来。", prose, x + w)
    put("19", f"只返回含“{item}”的整句。", prose, y)
    put("49", f"含“{item}”的这句和它前后各一句原样连着摘出来。", prose, x + y + z)
    put("26", f"按字符从左边截取{n % 6 + 3}个字，含标点。", prose, prose[: n % 6 + 3])
    put(
        "27",
        "只保留含句号在内超过6个字符的句子，逐句换行。",
        prose,
        "\n".join(v for v in lines if len(v) > 6),
    )
    put(
        "14",
        "统计汉字个数，忽略数字和标点，只答整数。",
        text,
        sum("\u4e00" <= v <= "\u9fff" for v in text),
    )
    put(
        "15",
        "按数字、汉字、英文字母的顺序报个数，用英文逗号隔开。",
        a + code,
        f"{len(str(n)) + len(str(m))},{len(a)},2",
    )
    put(
        "18",
        "逐行用 1. 这样的编号，点后一个半角空格。",
        "\n".join(lines),
        "\n".join(f"{i}. {v}" for i, v in enumerate(lines, 1)),
    )
    put("23", "按行拆开，用一个竖线拼接。", "\n".join(lines), "|".join(lines))
    put(
        "34",
        "交换第2和第4个字符，其他位置保持。",
        code,
        code[0] + code[3] + code[2] + code[1] + code[4:],
    )
    put("35", "补到八位数字，左侧添0。", str(n * m), str(n * m).zfill(8))
    put("36", "字母部分和数字部分之间加一条短横线。", f"RX{n * m}", f"RX-{n * m}")
    put("37", "把姓名和工号用下划线连起来。", f"姓名={a}，工号={code}", a + "_" + code)
    words = f"{item}在{site}，{a}领了{item}，{b}也领了{item}。"
    hits = [i + 1 for i in range(len(words)) if words.startswith(item, i)]
    put(
        "38 46",
        f"第三次出现“{item}”的首字位置？标点也算，从1开始只报数字。",
        words,
        hits[2],
    )
    put(
        "39",
        f"列出“{item}”每次出现的起始位置，从1计且含标点，用逗号分隔。",
        words,
        ",".join(map(str, hits)),
    )
    put(
        "40",
        f"仅将第二处“{item}”替换成“样品”。",
        words,
        words[: hits[1] - 1] + "样品" + words[hits[1] - 1 + len(item) :],
    )
    put(
        "41",
        f"第一次“{b}”前面紧挨的三个字符是什么？标点也算。",
        words,
        words[words.index(b) - 3 : words.index(b)],
    )
    put(
        "42",
        "取出方括号之间的内容，不含括号。",
        f"{a}[{site}-{n}]{item}",
        f"{site}-{n}",
    )
    put(
        "43",
        f"哪个候选与“{site}”等长，且只有最后一个字不同？只给词。",
        f"通行证、{site[:-1]}亭、{site}入口",
        site[:-1] + "亭",
    )
    put(
        "44",
        "从模拟记录里提取符合正则 [A-Z]{2}[0-9]{4} 的完整字段，空格分词。",
        f"R89 {code} WX{n:02}{m:02} xx1234",
        f"WX{n:02}{m:02}",
    )
    put(
        "45",
        "取出符合通配符 Q* 的字段，顺序不变，以空格分隔。",
        f"Q{n} P{n} Q{m} T{n}",
        f"Q{n} Q{m}",
    )
    put(
        "47",
        "第1至2个字符和第5至7个字符直接拼接。标点也算，从1开始。",
        prose,
        prose[:2] + prose[4:7],
    )
    put(
        "48",
        "数到第三个汉字，英文、数字和标点都跳过。只写那个字。",
        code + "：" + a + "，" + site,
        (a + site)[2],
    )
    put(
        "50",
        "改正错别字，只给改后的句子。",
        f"{a}己经到了{site}。",
        f"{a}已经到了{site}。",
    )
    put(
        "51",
        "改用中文逗号和句号，不改字。",
        f"{a}到了,{b}还在路上.",
        f"{a}到了，{b}还在路上。",
    )
    put("52", "只删掉多余的第二个“了”。", f"{a}领了了{item}。", f"{a}领了{item}。")
    put("54", "删掉空行，保留各非空行。", parts, "\n".join(lines))
    put(
        "55",
        "改成 YYYY-MM-DD，月和日各占两位。",
        f"2025年{m % 12 + 1}月{n % 27 + 1}日",
        f"2025-{m % 12 + 1:02}-{n % 27 + 1:02}",
    )
    put("60", "只去掉零宽空格 U+200B。", a + "\u200b" + site, a + site)
    # Surnames are ordered by their initials, no ambiguous heteronyms.
    names = [f"白{a[-1]}", f"林{b[-1]}", f"王{c[-1]}"]
    put(
        "10",
        "按姓的拼音升序排列，用顿号隔开。",
        "、".join(names[1:] + names[:1]),
        "、".join(names),
    )
    same = n % 2 == 0
    second = text if same else text.replace(str(n), str(n + 1))
    put(
        "12 20",
        "逐字符比较两行，只答相同或不同。",
        text + "\n" + second,
        "相同" if same else "不同",
    )
    xs = f"{a} {n} 已交\n{b} {m} 待交\n{c} {n + 4} 已交"
    put("62 63 67", f"每行是姓名、数量和状态。列出数量超过{n}且已交的所有姓名。", xs, c)
    put(
        "64",
        "删掉待交的整行，保留其余行。",
        xs,
        xs.splitlines()[0] + "\n" + xs.splitlines()[2],
    )
    put(
        "65 66",
        f"数量不少于{n}的行把状态统一换成复核，其余不变。",
        xs,
        xs.replace("已交", "复核"),
    )
    put(
        "68",
        "只保留姓名。操作仅限第二、三行，首行原样。",
        xs,
        xs.splitlines()[0] + "\n" + b + "\n" + c,
    )
    put("69", "只给出已交者姓名，按数量从高到低，用顿号分隔。", xs, c + "、" + a)
    put(
        "70",
        "按状态整理，先已交后待交，同组按原顺序。格式为状态、全角冒号、顿号分隔的姓名，每组一行。",
        xs,
        f"已交：{a}、{c}\n待交：{b}",
    )
    put(
        "71 73",
        "哪些行的第二列不是纯数字？用英文逗号列出行号，从1开始。",
        xs.replace(f" {m} ", f" {m}件 "),
        "2",
    )
    docs = f"甲：{a}、{c}\n乙：{b}、{c}"
    put(
        "74 76",
        "合并两份名单，重复的只取第一次出现，用顿号隔开。",
        docs,
        f"{a}、{c}、{b}",
    )
    put("75 78", "找出两份名单都有的姓名。", docs, c)
    put(
        "77 83",
        "两份名单一致吗？只输出甲独有和乙独有的姓名，中间用斜杠。",
        docs,
        a + "/" + b,
    )
    d(
        1,
        "79 80 81 82",
        f"甲〔{m}日〕申请借{n}份{item}。乙〔{m + 2}日〕批准甲的申请。丙〔{m + 1}日〕通知补签名。\n给三份文件分类，按日期梳理它们的关系。",
        f"甲是借用申请，提出借{n}份{item}。丙是补件通知，要求补签名。乙是审批结果，批准了甲的申请。",
    )
    versions = f"初稿：{a}在{site}等{b}。\n修订：{a}在门口等{b}。"
    put(
        "85 87 88",
        "用 旧内容→新内容 记录地点改动，只填变化的短语。",
        versions,
        site + "→门口",
    )
    put(
        "86 90 92",
        "拒绝地点修订，撤回到初稿，只给正文。",
        versions,
        f"{a}在{site}等{b}。",
    )
    put(
        "89 93",
        "已撤销地点修改，现在重做并接受它，只给正文。",
        versions,
        f"{a}在门口等{b}。",
    )
    put(
        "84 91",
        f"在内存草稿里合并两条修改，地点按修订，人名把{b}换为{c}。以“v2|正文”输出版本快照，不写文件。",
        versions,
        f"v2|{a}在门口等{c}。",
    )
