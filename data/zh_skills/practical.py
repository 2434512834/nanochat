from random import Random

from .core import dump


def long_notes(d, p):
    a, b, c, city, site, item, event, _verb, n, m, _t = p
    rng = Random(n)
    terms = [
        "后门",
        "前厅",
        "展板",
        "窗户",
        "雨棚",
        "纸箱",
        "讲台",
        "桌椅",
        "花盆",
        "白板",
        "走廊",
        "伞架",
        "录音笔",
        "指示牌",
        "照明灯",
        "推车",
        "水壶",
        "钥匙柜",
    ]
    actions = [
        "查过一遍，没有发现损坏。",
        "的位置已记在平面图上。",
        "的交接照片已存入工作相册。",
        "旁边有一处积水，已擦干。",
        "的标签容易脱落，换了防水纸。",
        "附近要留出一条通道。",
        "需要再核对一次编号。",
        "的旧标签已经揭掉。",
        "周围的包装纸已清走。",
        "旁边放着昨晚登记的失物。",
        "的清洁工作排在闭馆后。",
        "由午班同事负责复查。",
        "旁的临时围栏已撤走。",
        "列入本周检查清单。",
    ]
    noise = rng.sample([x + y for x in terms for y in actions], 72)

    def notes(i, j):
        return "\n".join(f"巡查{idx + 1:02}　{noise[idx]}" for idx in range(i, j))

    pid = f"{city[0]}-{n}{m}"
    log = (
        f"【甲·筹备单】{m}日，{site}的{event}编号{pid}。最初由{a}保管{n}份{item}，{b}负责复核。\n"
        + notes(0, 24)
        + f"\n【乙·次日交班】{pid}的保管人改为{c}，复核人没变。保管人把其中{m}份交给入口处。\n"
        + notes(24, 49)
        + f"\n【丙·旧表的复印件】{pid}保管人仍填着{a}。此表打印于交班前。\n"
        + notes(49, 72)
        + f"\n【丁·{m + 2}日勘误】乙中的“保管人”指接任的人。此人今天又交出了2份，其余仍在此人手中。"
    )
    d(
        8,
        "1 3 4 5 6 7 10 14 16 18 19 23 24",
        log
        + f"\n忽略巡查杂项。丁末尾的“此人”是谁？现在手里还有几份{item}？用姓名和整数作答，以竖线隔开。",
        f"{c}|{n - m - 2}",
        True,
        case="长上下文",
        level=3,
    )
    d(
        8,
        "2 8 9 11 12 13 15 17 20",
        log
        + "\n按时间压缩四份材料，只写与物资有关的变化。说明人员关系，纠正表面矛盾，标注出处。",
        f"〔甲〕{m}日，{a}保管{n}份{item}，{b}复核。〔乙〕{m + 1}日，{c}接任并交出{m}份，复核人仍是{b}。〔丙〕是交班前的副本，不能代表新分工。〔丁〕{m + 2}日，{c}又交出2份，余{n - m - 2}份。",
        case="长上下文",
        level=3,
    )
    hist = [
        f"我在跟进{pid}，暂记{a}保管{item}，{b}复核。",
        f"已记在这段对话里，{a}保管，{b}复核。",
    ]
    for j in range(5):
        hist.extend(
            [
                f"{site}的巡查又来了一批，跟物资登记分开。以下第一项检查对象是什么？\n"
                + notes(j * 9, j * 9 + 9),
                next(v for v in terms if noise[j * 9].startswith(v)) + "。",
            ]
        )
        if j == 1:
            hist.extend(
                [
                    f"刚获悉{pid}的保管人换成了{c}。",
                    "明白，只更新保管人，复核人维持不变。",
                ]
            )
    d(
        8,
        "21 22 25",
        f"回到{pid}。最终保管人和复核人分别是谁？用顿号分开，只给姓名。",
        c + "、" + b,
        True,
        history=hist,
        case="跨轮次",
        level=3,
    )


def generate(d, p):
    _a, _b, _c, city, site, item, event, verb, n, m, _t = p
    long_notes(d, p)
    queries = [
        (14, "网页搜索", f"{city} {event} 主办方官网", "找到主办方页面"),
        (15, "网页阅读", f"https://example.org/guide/{n}", "阅读指定网页的正文"),
        (16, "新闻查询", f"{city} 最新文化消息", "查最近报道"),
        (17, "天气查询", f"{city} 明早", "查天气预报"),
        (18, "时间查询", f"{city} 现在", "查当地时间"),
        (19, "汇率查询", f"USD/CNY 6月{m}日", "查指定日期的汇率"),
        (20, "地图查询", f"{city}火车站 到 {site}", "找路线"),
        (21, "数据库查询", f"库存表 编号{n}", "在已授权的结构化表中查询"),
        (22, "文件检索", f"交接说明{n}.txt", "在授权目录中找文件"),
        (23, "知识库检索", f"{site} 借用规程", "查内部制度库"),
        (25, "API调用", f"/demo/orders/{n}", "按接口路径读取模拟订单"),
        (26, "计算器调用", f"{n}*{m}+1", "用精确计算服务计算"),
        (27, "词典查询", f"{verb}", "查词义"),
        (28, "百科查询", f"{city} 地理概况", "查百科条目"),
    ]
    pool = list(queries)
    rng = Random(n)
    for tag, tool, query, goal in queries:
        alt = rng.sample([r[1] for r in pool if r[1] != tool], 2) + [tool]
        rng.shuffle(alt)
        prefix = ["仅规划", "生成模拟调用", "写出请求，不执行"][
            0 if n < 49 else 1 if n < 51 else 2
        ]
        d(
            19,
            f"3 4 6 7 8 {tag}",
            f"{prefix}。目标是{goal}。候选工具有{'、'.join(alt)}。参数原文为「{query}」。只输出紧凑JSON，依次给tool和q，工具用候选原名，q照抄参数，不加外层书名括号。",
            dump({"tool": tool, "q": query}),
            True,
            case="模拟工具",
        )
    d(
        19,
        "1 2 5 11",
        f"想知道{city}此刻有没有下雨，雨停后从车站去{site}步行多久。需要哪些工具？",
        "先查当地实时天气和逐时预报，再用地图定位出发点和目的地并查询步行时间。若有多个车站，先确认是哪一站。",
    )
    d(
        19,
        "9 10 12 13 35",
        f"我问的是{city}的天气。模拟接口返回另一座城市的数据，重试又超时。你能说现在是晴天吗？",
        "不能。首次结果的城市不匹配，重试也没有拿到有效数据。目前无法确认当地天气。",
    )
    d(
        19,
        "24 29 30 31 32 33 34",
        f"根据检索片段回答{site}限额，给出依据。〔1〕馆方现行章程：限{n}人。〔2〕转发〔1〕：限{n}人。〔3〕旧帖：限{m}人。",
        f"现行限额为{n}人〔1〕。〔2〕是同一消息的转发，不能算第二份独立证据。〔3〕是旧帖，应以馆方现行章程为准。",
    )
    d(
        20,
        "1 7 8 17 18",
        f"有一列{item}编号，样例为 [' {n}', '', '{n}', '{m} ']。写Python函数清掉首尾空格和空值，保留首次出现的顺序去重，说明原理。",
        "def clean(ids):\n    return list(dict.fromkeys(x.strip() for x in ids if x.strip()))\n\n字典键保持插入顺序，相同编号只留下第一次插入的位置。",
    )
    d(
        20,
        "2 23",
        f"Python 的 list(range({m}, {m + 8}, 3)) 返回什么？解释边界。",
        f"[{m}, {m + 3}, {m + 6}]。从{m}开始每次加3，右端点{m + 8}不含在范围中。",
    )
    d(
        20,
        "3 4 5 6 13",
        f"下面的函数本应判断库存能否满足需求，库存恰好足够时却出错。指出原因，补全修正版并写两个边界断言。\ndef enough(stock, need): return stock > need\n需求按{n}份测试。",
        f"原比较排除了相等情况，应改用大于等于。\n\ndef enough(stock, need):\n    return stock >= need\n\nassert enough({n}, {n})\nassert not enough({n - 1}, {n})",
    )
    d(
        20,
        "9",
        f"写一个传给 Python re.fullmatch 的正则表达式，匹配前缀EV{m}-和恰好四位半角数字。只给表达式，不加引号。",
        f"EV{m}-[0-9]{{4}}",
    )
    d(
        20,
        "10",
        f"表 supplies(name, qty) 中，查询库存不少于{n}的名称，按名称升序。写一条只读SQL。",
        f"SELECT name FROM supplies WHERE qty >= {n} ORDER BY name ASC;",
    )
    d(
        20,
        "11",
        f"仅查看当前目录下 event_{n}.log 的最后{m}行，给一个 Linux 命令。",
        f"tail -n {m} event_{n}.log",
    )
    d(
        20,
        "12",
        f"写两行YAML，键依次是city、limit，值为{city}和整数{n}。冒号后一个空格，不加引号。",
        f"city: {city}\nlimit: {n}",
        True,
    )
    d(
        20,
        "14 20 21 22",
        f"内部查询 GET /events/{n} 经服务层读取数据库。给接手同事写一段接口说明，并设计一个贯穿三层的集成测试。",
        f"此接口按活动编号读取活动详情。路由解析编号，服务层查询数据库并组织响应。测试时在隔离库写入编号{n}、名称为{event}的记录，向 /events/{n} 发起 GET，核对响应状态和名称，最后回滚测试数据。",
    )
    d(
        20,
        "15 16 19",
        f"审查代码 [i for i in range({n}) if i in allowed_list]。允许列表很长，内容为整数，如何重构以减少反复扫描？",
        f"先构建一次集合，再逐个判断成员关系。遍历顺序仍由 range 决定。\n\nallowed = set(allowed_list)\nresult = [i for i in range({n}) if i in allowed]",
    )
