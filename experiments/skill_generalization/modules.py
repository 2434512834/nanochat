"""One narrow, checkable task per family in the user's capability catalog."""

import json
import random
from string import ascii_uppercase

NAMES = "明华安乐平夏冬云北南星兰叶清岚月青晨江桥"
ITEMS = "书伞杯笔琴糖猫灯鞋花茶球帽信包船车鱼画树"
PLACES = [
    "苏州",
    "杭州",
    "北京",
    "成都",
    "上海",
    "南京",
    "广州",
    "武汉",
    "西安",
    "深圳",
    "桂林",
    "重庆",
]
COLORS = "红黄蓝绿黑白紫灰橙粉金银"
ADJ = [
    "快乐",
    "激动",
    "开心",
    "高兴",
    "欣喜",
    "兴奋",
    "愉快",
    "惊喜",
    "难过",
    "伤心",
    "失落",
    "悲伤",
    "沮丧",
    "低落",
    "烦闷",
    "难受",
]
COUNTRIES = dict(
    p.split("/")
    for p in [
        "中国/北京",
        "日本/东京",
        "韩国/首尔",
        "泰国/曼谷",
        "法国/巴黎",
        "英国/伦敦",
        "德国/柏林",
        "意大利/罗马",
        "印度/新德里",
        "奥地利/维也纳",
        "希腊/雅典",
        "加拿大/渥太华",
        "俄罗斯/莫斯科",
        "埃及/开罗",
        "西班牙/马德里",
        "丹麦/哥本哈根",
        "芬兰/赫尔辛基",
        "挪威/奥斯陆",
        "瑞典/斯德哥尔摩",
        "美国/华盛顿",
        "葡萄牙/里斯本",
        "波兰/华沙",
        "澳大利亚/堪培拉",
        "巴西/巴西利亚",
        "古巴/哈瓦那",
        "阿根廷/布宜诺斯艾利斯",
        "越南/河内",
        "新西兰/惠灵顿",
        "爱尔兰/都柏林",
        "巴基斯坦/伊斯兰堡",
        "蒙古/乌兰巴托",
        "冰岛/雷克雅未克",
    ]
)
TITLES = [
    "精确复制",
    "阅读归属",
    "订票追问",
    "情绪变化",
    "颜色短语英译",
    "金额抽取",
    "词类标注",
    "远距查值",
    "首都问答",
    "高矮传递",
    "两位数加法",
    "五七言识别",
    "证据来源",
    "把字句改写",
    "组合命名",
    "JSON输出",
    "按指令变换",
    "依赖排序",
    "工具选择和参数",
    "Python切片",
    "更新偏好",
    "核对并修正",
    "标识脱敏",
]


def item(task, r, n):
    a, b, c = r.sample(NAMES, 3)
    i, j, _k = r.sample(ITEMS, 3)
    x, y, z = r.sample(COLORS, 3)
    city, other = r.sample(PLACES, 2)
    u, v = r.sample(range(10, 100), 2)
    text = "".join(r.choices(ascii_uppercase, k=r.randint(3, 6)))
    flip = r.randrange(2)
    if task == 1:
        return (
            ["复制{}给我", "把{}照抄一遍", "请原样返回{}", "请逐字复述{}谢谢"],
            text,
            text,
            text,
        )
    if task == 2:
        key = (a, b)[flip]
        body = f"小{a}带了{i}，小{b}带了{j}。小{key}"
        return (
            ["{}带了什么？", "{}拿了什么？", "{}手里是哪样物品？"],
            body,
            (i, j)[flip],
            (a, i, b, j, key),
        )
    if task == 3:
        parts = [f"小{a}", f"从{city}", f"到{other}", f"买{u}张票"]
        missing = r.choice([1, 2, 3])
        parts.pop(missing)
        return (
            ["还要问什么？{}", "订票缺什么？{}", "{}，订票信息差哪项？"],
            "".join(parts),
            ["", "出发地", "目的地", "票数"][missing],
            tuple(parts),
        )
    if task == 4:
        before, after = r.sample(ADJ, 2)
        body = f"小{a}先很{before}，后来很{after}"
        return (
            ["现在情绪正面还是负面？{}", "判断最终情绪：{}", "{}。最后的心情如何？"],
            body,
            ("正面" if ADJ.index(after) < 8 else "负面"),
            (a, before, after),
        )
    if task == 5:
        noun = r.choice("猫狗车花鸟船树伞灯书")
        size = r.choice("大小长短新旧")
        d = dict(
            zip(
                COLORS + "猫狗车花鸟船树伞灯书大小长短新旧",
                [
                    "red",
                    "yellow",
                    "blue",
                    "green",
                    "black",
                    "white",
                    "purple",
                    "gray",
                    "orange",
                    "pink",
                    "gold",
                    "silver",
                    "cat",
                    "dog",
                    "car",
                    "flower",
                    "bird",
                    "boat",
                    "tree",
                    "umbrella",
                    "lamp",
                    "book",
                    "big",
                    "small",
                    "long",
                    "short",
                    "new",
                    "old",
                ],
            )
        )
        body = size + x + "色的" + noun
        return (
            ["英译：{}", "翻成英文：{}", "{}用英语怎么说？"],
            body,
            " ".join(d[t] for t in (size, x, noun)),
            body,
        )
    if task == 6:
        body = f"单号{u}，实付{v}元" if flip else f"实付{v}元，单号{u}"
        return (
            ["只写金额数字：{}", "提取实付数值：{}", "{}，花了多少元？"],
            body,
            v,
            (u, v),
        )
    if task == 7:
        labels = ["人名", "地点", "物品"]
        words = ["小" + a, city, i]
        r.shuffle(words)
        key = r.choice(words)
        body = "、".join(words) + f"中，{key}"
        return (
            ["{}属于哪类？", "{}的类型？", "给下列词标注类别：{}是什么？"],
            body,
            labels[["小" + a, city, i].index(key)],
            (a, city, i, key),
        )
    if task == 8:
        rec = list(zip(r.sample(NAMES, n), r.sample(ITEMS, n)))
        key, answer = r.choice(rec)
        body = "；".join(a + "=" + i for a, i in rec) + "。" + key
        return (
            ["{}=?", "{}对应什么？", "从清单查找：{}的值是？"],
            body,
            answer,
            tuple(rec),
        )
    if task == 9:
        first, second = r.sample(list(COUNTRIES), 2)
        body = f"{first}和{second}，" + ("前者" if flip else "后者")
        key = first if flip else second
        return (
            ["{}的首都是？", "请回答{}的首都。", "{}的首都叫什么名字？"],
            body,
            COUNTRIES[key],
            tuple(sorted((first, second))) + (key,),
        )
    if task == 10:
        premises = [a + "比" + b + "高", b + "比" + c + "高"]
        r.shuffle(premises)
        query = r.choice(["高", "矮"])
        body = "，".join(premises) + "。" + (a + c if flip else c + a) + "谁更" + query
        return (
            ["{}？", "判断：{}？", "请根据关系回答，{}呢？"],
            body,
            a if query == "高" else c,
            (a, b, c),
        )
    if task == 11:
        return (
            ["计算{}", "{}等于几", "请只返回{}的结果。"],
            f"{u}+{v}",
            u + v,
            tuple(sorted((u, v))),
        )
    if task == 12:
        lines = [
            r.choice("春秋冬夏晨暮云月")
            + "风"
            + r.choice("吹满过绕")
            + r.choice("山湖江花竹松")
            + r.choice("间上中旁外前岸畔")
            for _ in range(2)
        ]
        if flip:
            lines = [
                r.choice(["一夜", "千里", "几度", "今朝", "昨夜"]) + s for s in lines
            ]
        return (
            ["几言？{}", "判断五言或七言：{}", "{}。这副诗句每句几言？"],
            "，".join(lines),
            "七言" if flip else "五言",
            tuple(lines),
        )
    if task == 13:
        which = r.randrange(3)
        target = (
            [u, v][which]
            if which < 2
            else r.choice([t for t in range(10, 100) if t not in (u, v)])
        )
        body = f"甲报{u}人，乙报{v}人。{target}人"
        return (
            ["{}出自甲乙还是无？", "{}的来源？", "核查：{}由谁报告？"],
            body,
            ["甲", "乙", "无"][which],
            (u, v),
        )
    if task == 14:
        body = f"小{a}把{i}送给了小{b}。"
        return (
            ["改成被字句：{}", "换用被字句：{}", "{}请改成被动表达。"],
            body,
            f"{i}被小{a}送给了小{b}。",
            (a, i, b),
        )
    if task == 15:
        # Exact score covers only the requested constrained name, not aesthetic merit.
        body = x + "色、" + a + "光、小" + i
        return (
            [
                "各取首字、首字、末字起名：{}",
                "取一一二字起名：{}",
                "{}。用颜色、光名首字和末字造名。",
            ],
            body,
            x + a + i,
            (x, a, i),
        )
    if task == 16:
        body = f"姓名{a}，年龄{u}"
        return (
            [
                "按name,age输出JSON：{}",
                "转JSON(name,age)：{}",
                "{}。请给出紧凑的姓名年龄JSON。",
            ],
            body,
            json.dumps(
                {"name": a, "age": u}, ensure_ascii=False, separators=(",", ":")
            ),
            (a, u),
        )
    if task == 17:
        which = r.randrange(3)
        command = ["原样", "倒序", "小写"][which]
        return (
            ["请{}", "只按要求输出：{}", "照以下方式处理，{}。"],
            command + "输出" + text,
            [text, text[::-1], text.lower()][which],
            text,
        )
    if task == 18:
        pairs = [a + "先于" + b, b + "先于" + c]
        r.shuffle(pairs)
        return (
            ["按顺序排：{}", "写执行顺序：{}", "{}。从先到后只列代号。"],
            "，".join(pairs),
            a + b + c,
            (a, b, c),
        )
    if task == 19:
        hour = r.randrange(24)
        words = ["天气", "车次", "酒店"]
        tool = r.randrange(3)
        body = f"{city}{hour}点的{words[tool]}"
        return (
            ["调用哪个接口？{}", "生成函数调用：{}", "{}，请写工具名及参数。"],
            body,
            ["天气", "火车", "住宿"][tool] + f"({city},{hour})",
            (city, hour, tool),
        )
    if task == 20:
        op = r.choice(["[::-1]", "[:2]", "[-2:]"])
        return (
            ["Python输出？{}", "运行结果：{}", "{}这行代码会打印什么？"],
            f"print('{text}'{op})",
            {"[::-1]": text[::-1], "[:2]": text[:2], "[-2:]": text[-2:]}[op],
            text,
        )
    if task == 21:
        body = f"我叫小{a}，喜欢{x}色。\n改成{y}色。\n小{b}喜欢{z}色。"
        return (
            ["{}我现在喜欢什么颜色？", "{}我的最新喜好？", "{}现在我偏爱哪种颜色？"],
            body,
            y + "色",
            (a, x, y, b, z),
        )
    if task == 22:
        value = text[:3]
        t = r.randrange(3)
        other = (
            value
            if flip
            else value[:t]
            + r.choice(ascii_uppercase.replace(value[t], ""))
            + value[t + 1 :]
        )
        body = f"原文{value}，抄本{other}"
        return (
            [
                "相同答对，否则改正：{}",
                "核对，正确答对否则写原文：{}",
                "{}。对就说对，错则重写。",
            ],
            body,
            ("对" if flip else value),
            value,
        )
    if task == 23:
        value = f"{r.randint(0, 999999):06}"
        return (
            [
                "编号仅保留末两位，其他用星号：{}",
                "前四位用*替换：{}",
                "{}请遮住开头四位，只露末两位。",
            ],
            value,
            "****" + value[-2:],
            value,
        )
    raise ValueError(task)


def cases(task, size=384, panel=0, varied=False):
    # Select disjoint underlying examples BEFORE rendering. Rewrite pairs intentionally
    # reuse test content, never training or development content.
    from variants import EXTRA

    used = set()
    wording = random.Random(task * 131 + 77)
    out = {}
    for group, count, seed in [
        ("dev", 64, 30),
        ("test0", 128, 31),
        ("test1", 128, 32),
        ("train", size, 42),
    ]:
        r = random.Random(task * 1000 + seed)
        pairs, rewrites = [], []
        for _ in range(50000):
            forms, body, answer, key = item(task, r, 6)
            if key in used:
                continue
            used.add(key)
            template = r.choice(forms[:-1])
            if varied and group == "train":
                template = wording.choice(forms[:-1] + EXTRA[task - 1])
            pairs.append((template.format(body), str(answer)))
            rewrites.append((forms[-1].format(body), str(answer)))
            if len(pairs) == count:
                break
        if len(pairs) != count:
            raise ValueError((task, group, len(pairs), count))
        if group == "test" + str(panel):
            out["same"], out["rewrite"] = pairs, rewrites
        elif group in ("dev", "train"):
            out[group] = pairs
    if task == 8:
        r = random.Random(701 + panel)
        far = [item(task, r, 20) for _ in range(128)]
        out["far"] = [(forms[0].format(body), answer) for forms, body, answer, _ in far]
    return out
