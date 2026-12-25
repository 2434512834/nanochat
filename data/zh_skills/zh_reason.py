"""Grounded concepts, checkable intermediate answers and calibrated abstentions."""

import operator
from string import ascii_uppercase

from .language import LESSONS
from .prompt_io import dump


# The hierarchy probes an unseen category -> superclass edge as well as
# an unseen instance. Use the same partition for the distractor's edge.
# category, superclasses, typical use, instances (train, dev, test, ood)
_KNOWLEDGE = (
    ("水果", ("食物", "农产品", "植物性食品", "生鲜食品"), "食用", "苹果", "橙子", "葡萄", "荔枝"),
    ("乐器", ("器具", "文化用品", "演奏工具", "音乐器材"), "演奏", "钢琴", "古筝", "小提琴", "长笛"),
    ("鸟类", ("动物", "脊椎动物", "恒温动物", "生物"), "筑巢", "喜鹊", "麻雀", "燕子", "画眉鸟"),
    ("文具", ("用品", "文教用品", "学习用品", "办公用品"), "书写", "钢笔", "铅笔", "圆珠笔", "毛笔"),
    ("花卉", ("植物", "观赏植物", "园艺植物", "园艺作物"), "观赏", "月季", "牡丹", "菊花", "兰花"),
)
# The type, its use and all four parent edges stay together. The extra
# instances below never cross a partition, including as a distractor.
_MORE_KNOWLEDGE = (
    ("蔬菜", ("食材", "农产品", "植物性食品", "生鲜食品"), "烹饪", "菠菜", "芹菜", "白菜", "油麦菜"),
    ("鞋类", ("服饰", "穿戴用品", "日用品", "消费品"), "护脚", "球鞋", "布鞋", "凉鞋", "雨靴"),
    ("茶具", ("器皿", "饮具", "生活用品", "家居用品"), "饮茶", "茶杯", "茶壶", "盖碗", "公道杯"),
    ("灯具", ("设备", "照明器材", "日用品", "生活用品"), "照明", "台灯", "吊灯", "壁灯", "落地灯"),
    ("船舶", ("交通工具", "运输工具", "水上载具", "运载工具"), "航行", "轮船", "帆船", "游艇", "渡轮"),
    ("量具", ("工具", "测量工具", "计量器具", "器具"), "测量", "卷尺", "直尺", "游标卡尺", "千分尺"),
    ("棋类", ("游戏", "智力活动", "竞技项目", "文体活动"), "对弈", "围棋", "象棋", "跳棋", "五子棋"),
    ("哺乳动物", ("动物", "脊椎动物", "恒温动物", "生物"), "哺乳", "大象", "海豚", "老虎", "斑马"),
    ("球类运动", ("运动", "体育项目", "体育活动", "文体活动"), "锻炼", "篮球运动", "排球运动", "网球运动", "羽毛球运动"),
    ("调味品", ("食品", "食材", "烹饪原料", "厨房用品"), "调味", "食盐", "酱油", "陈醋", "胡椒粉"),
    ("打字设备", ("设备", "输入设备", "输入工具", "器具"), "打字", "机械键盘", "薄膜键盘", "蓝牙键盘", "打字机"),
)
_SENSE = (
    ("开", "开门", "打开", "开车", "驾驶"),
    ("打", "打电话", "拨打", "打伞", "撑起"),
    ("花", "鲜花", "花朵", "花钱", "耗费"),
    ("深", "河水深", "深度大", "感情深", "深厚"),
)


def concept(c):
    person, = c.names(1)
    bank = _KNOWLEDGE + _MORE_KNOWLEDGE if c.generalization else _KNOWLEDGE
    source, decoy = c.rng.sample(bank, 2)
    category, parents, use = source[:3]
    parent = parents[c.partition]
    item = source[3 + c.partition]
    # One query probes a familiar type edge. A second requires combining two
    # edges, with a fresh instance and a distractor from another class.
    header = c.phrasing(f"{person}在做分类题。", f"请帮{person}整理知识卡。", f"{person}想弄清一件事。")
    choices = "、".join(c.rng.sample([category, decoy[0]], 2))
    rows = [c.row("category", header + f"{item}属于{choices}中的哪一类？只写类别。",
                  category, holdout=["entity"], concept_axis="direct")]
    facts = [f"{item}属于{category}", f"{category}属于{parent}", f"{decoy[0]}属于{decoy[1][c.partition]}"]
    if c.level >= 3:
        facts.append(f"{decoy[3+c.partition]}属于{decoy[0]}")
    c.rng.shuffle(facts)
    q = f"从{item}出发，沿归属关系走两步，到达哪一类？只给名称。"
    rows.append(c.row("hierarchy", header + "。".join(facts) + "。" + q, parent,
                      holdout=["entity", "composition"], concept_axis="two_hop"))
    alias = person + c.rng.choice(("之星", "新秀", "珍品", "精选"))
    labels = "、".join(c.rng.sample([use, decoy[2]], 2))
    rules = [f"{category}对应{use}", f"{decoy[0]}对应{decoy[2]}"]
    c.rng.shuffle(rules)
    q = (f"{person}给一种{category}起了别名“{alias}”。按典型活动或用途分类，"
         f"{'，'.join(rules)}。从{labels}中选出与“{alias}”对应的一项。只写选项内容。")
    rows.append(c.row("transfer", q, use, holdout=["entity"], concept_axis="context_transfer"))
    # Match the original zh_skills LESSONS split. Keep a separate OOD lexicon.
    if c.split == "ood":
        word, synonym, antonym = c.rng.choice((("简单", "简易", "复杂"), ("勇敢", "英勇", "胆怯")))
    else:
        lesson = (c.rng.randrange(4), 4, 5)[c.partition]
        word, synonym, antonym = LESSONS[lesson][8:11]
    if c.index % 3 == 0:
        word, left, meaning, right, other = _SENSE[c.partition]
        if c.rng.randrange(2):
            left, meaning, right, other = right, other, left, meaning
        options = "、".join(c.rng.sample([meaning, other], 2))
        question = f"比较“{left}”与“{right}”。前者中的“{word}”表示什么？只从{options}中选一个词。"
        skill, answer = "polysemy", meaning
    else:
        near = c.index % 3 == 1
        options = "、".join(c.rng.sample([synonym, antonym], 2))
        question = f"从{options}中选“{word}”的{'近义' if near else '反义'}词，只写所选词。"
        skill, answer = ("synonym", synonym) if near else ("antonym", antonym)
    rows.append(c.row(skill, header + question, answer, concept_axis="lexical"))
    if c.generalization:
        other = decoy[3 + c.partition]
        choices = "、".join(c.rng.sample([item, other], 2))
        bindings = [f"{item}属于{category}", f"{other}属于{decoy[0]}"]
        c.rng.shuffle(bindings)
        rows.append(c.row("inverse_use", header + "，".join(bindings) + "。"
                          + "，".join(rules) + f"。从{choices}中选出对应“{use}”的一项，只写名称。",
                          item, holdout=["entity", "composition"], concept_axis="inverse"))
    return rows


def _evidence(c, facts, supporting):
    letters = c.rng.sample(ascii_uppercase, len(facts))
    lines = [f"[{letter}] {fact}" for letter, fact in zip(letters, facts, strict=True)]
    c.rng.shuffle(lines)
    return "\n".join(lines), sorted(letters[i] for i in supporting)


def _render(c, skill, header, context, question, direct, steps, answer, evidence, *, unseen=False):
    holdout = ["composition"] if unseen else []
    if c.reasoning_order == "answer_only":
        prompt = f"{header}\n{context}\n{direct}\n只写答案，不附解释。"
        return c.row(skill, prompt, str(answer), holdout=holdout, reasoning_order=c.reasoning_order)
    steps = list(map(str, steps))
    if c.reasoning_order == "evidence_first":
        form = ("仅返回JSON对象。按以下顺序输出：evidence是所用资料的字母标记数组，按字母升序，不带方括号，"
                "steps是按计算或推导顺序排列的字符串数组，answer是答案字符串。")
        reference = dump(dict(evidence=evidence, steps=steps, answer=str(answer)))
    else:
        form = ("仅返回JSON对象。answer是答案字符串，steps是按计算或推导顺序排列的字符串数组，"
                "evidence是所用资料的字母标记数组，按字母升序，不带方括号。")
        if c.generalization:
            form += "请按上述字段顺序输出。"
        reference = dump(dict(answer=str(answer), steps=steps, evidence=evidence))
    prompt = f"{header}\n{context}\n{question}\n{form}"
    metadata = {"reasoning_order": c.reasoning_order} if c.generalization or c.reasoning_order != "answer_first" else {}
    return c.row(skill, prompt, reference, "reasoning", holdout=holdout, evidence=evidence, **metadata)


def _parallel_case(c, facts, alternative):
    """Two equally sized records. Neither the action nor its frequency selects the target."""
    day, other_day = c.rng.sample(("周一", "周二", "周三", "周四", "周五", "周六", "周日"), 2)
    site = c.site()
    other_site = c.site()
    if other_site == site:
        other_site = "北山会场"
    axis = c.rng.randrange(3)
    scope = f"{day}·{site}"
    other = f"{day if axis == 0 else other_day}·{site if axis == 1 else other_site}"
    prefix = f"仅看【{scope}】的记录。"
    return ([f"【{scope}】{f}" for f in facts] + [f"【{other}】{f}" for f in alternative], prefix)


def _reason(c, skill, facts, question, steps, answer, direct, alternative, *, unseen=False):
    size = len(facts)
    if c.generalization:
        facts, prefix = _parallel_case(c, facts, alternative)
        question, direct = prefix + question, prefix + direct
    elif c.level >= 4:
        distractor, = c.names(1)
        facts = [*facts, f"{distractor}上周在{c.site()}借了{c.values()[0]}本书。"]
    context, evidence = _evidence(c, facts, range(size))
    header = c.phrasing("请依据资料作答。", "逐步完成下面的问题。", "利用给定条件推理。", "先选出有用信息再处理。")
    return _render(c, skill, header, context, question, direct, steps, answer, evidence, unseen=unseen)


def _arithmetic(c, depth):
    a, b = c.values()
    who, = c.names(1)
    operators = {"+": operator.add, "-": operator.sub, "×": operator.mul, "÷": operator.floordiv}
    # Hold out the order of the *operations*, never just the wording.
    sequences = ("+×-+", "-+×-", "×-+×", "÷+×-")
    ood = c.split == "ood" and depth >= 2
    sequence = ("÷-×+" if ood else sequences[(c.index // 4) % len(sequences)])[:depth]
    value = a * b if sequence.startswith("÷") else a
    facts = [f"{who}的初始值为{value}。"]
    # Both records must be integer problems, even when the first operation is division.
    second_start = next(x for x in c.values() if x != a) if c.generalization else b
    other = second_start * b if sequence.startswith("÷") else second_start
    alternative = [f"{who}的初始值为{other}。"]
    steps = []
    for i, op in enumerate(sequence):
        operand = b if not i else c.values()[0]
        facts.append(f"第{i+1}步对当前值执行 {op} {operand}。")
        alternative.append(facts[-1])
        value = operators[op](value, operand)
        steps.append(value)
    direct = f"求{who}的最终值。"
    question = direct + "steps依次填每步完成后的整数值，不含初始值。"
    skill, answer = "arithmetic", value
    if c.index % 3 == 1:
        bad = c.rng.randrange(len(steps))
        draft = steps.copy()
        draft[bad] += c.rng.choice((-1, 1))
        question += (f"草稿的各步结果为{draft}。请纠错，steps仍填正确结果，"
                     "answer改为首个错误步号和正确最终值，中间用英文逗号连接，步号从1开始。")
        skill, answer = "find_error", f"{bad+1},{value}"
        direct += f"草稿的各步结果为{draft}。写首个错误步号和正确最终值，中间用英文逗号连接，步号从1开始。"
    return _reason(c, skill, facts, question, steps, answer, direct, alternative, unseen=ood)


def _record_contrasts(c):
    """Change a single premise at a time while keeping the question and labels fixed."""
    who, peer = c.names(2, similar=True)
    place = c.site()
    other = c.site()
    if other == place:
        other = "北山会场"
    first, second, third, fourth = c.rng.sample(("周一", "周二", "周三", "周四", "周五", "周六", "周日"), 4)
    action = c.variant(("借了", "归还了", "购买了", "捐出了"))
    book, another = c.rng.sample(("画册", "字典", "小说", "杂志"), 2)
    a, b = c.values()
    n, _ = c.values()
    base, changed = c.values()
    attr_count, peer_count = c.values()
    pivot = c.rng.randrange(2)
    absent = c.rng.randrange(2)
    header = c.phrasing("请依据资料作答。", "利用给定条件推理。", "先选出有用信息再处理。")
    direct = (f"{who}在{place}于{first}和{second}共{action}多少本{book}？"
              "写总数，任一天没有相应记录就写资料不足。")
    question = direct + "steps按题中日期顺序写两次数量，资料不足时steps和evidence都填空数组。"
    labels = c.rng.sample(ascii_uppercase, 6)
    order = c.rng.sample(range(6), 6)
    evidence = sorted(labels[:2])
    rows = []
    for variant in ("original", "swapped", "irrelevant", "missing"):
        x, y = (b, a) if variant == "swapped" else (a, b)
        missing = variant == "missing"
        counts = [n, n]
        counts[pivot] = x
        entries = (
            (who, fourth if missing and absent == 0 else first, place, counts[0], book),
            (who, fourth if missing and absent == 1 else second, place, counts[1], book),
            (who, third, place, y, book),
            (who, first, other, changed if variant == "irrelevant" else base, book),
            (who, second, place, attr_count, another),
            (peer, first, place, peer_count, book),
        )
        facts = [f"{person}{day}在{site}{action}{count}本{item}。"
                 for person, day, site, count, item in entries]
        context = "\n".join(f"[{labels[i]}] {facts[i]}" for i in order)
        rows.append(_render(c, "record_" + variant, header, context, question, direct,
                            [] if missing else counts, "资料不足" if missing else x + n,
                            [] if missing else evidence))
    return rows


def reasoning(c):
    depth = (1, 2, 3, 3, 4)[c.level - 1]
    rows = [_arithmetic(c, depth)]
    people = c.names(depth + 1, similar=c.level >= 4)
    parallel = people.copy()
    if c.generalization:
        replacements = c.names(depth + 2)
        parallel[-1] = next(p for p in replacements if p not in people)
    if c.rng.randrange(2):
        facts = [f"{x}比{y}早到。" for x, y in zip(people, people[1:])]
        question = (f"从{people[0]}开始还原到达次序。steps从第二位起依次填姓名。"
                    "answer填最后到的人名。")
        direct = f"从{people[0]}开始还原到达次序。最后到的人是谁？"
        alternative = [f"{x}比{y}早到。" for x, y in zip(parallel, parallel[1:])]
        rows.append(_reason(c, "ordering", facts, question, people[1:], people[-1], direct, alternative))
    else:
        facts = [f"{x}推荐了{y}。" for x, y in zip(people, people[1:])]
        question = (f"从{people[0]}起沿推荐关系走{depth}步到谁？"
                    "steps依次写出每一步到达的人名，answer写终点姓名。")
        direct = f"从{people[0]}起沿推荐关系走{depth}步到谁？"
        alternative = [f"{x}推荐了{y}。" for x, y in zip(parallel, parallel[1:])]
        rows.append(_reason(c, "multi_hop", facts, question, people[1:], people[-1], direct, alternative))

    a, b = c.values()
    who = people[0]
    variant = c.index % 5
    if variant == 0:
        facts = [f"{who}的两个测量值依次是{a}和{b}。"]
        question = "比较两个数。steps先写较小值再写较大值，answer写二者的非负差值。"
        x, y = c.values() if c.generalization else (a, b)
        if abs(x-y) == abs(a-b):
            y = x
        alternative = [f"{who}的两个测量值依次是{x}和{y}。"]
        extra = ("compare", facts, question, sorted((a, b)), abs(a-b), "两个测量值的非负差值是多少？", alternative)
    elif variant == 1:
        x, y = people[0], people[1]
        both = bool(c.rng.randrange(2))
        facts = [f"甲组仅有{x}。", f"乙组仅有{x if both else y}。"]
        question = "求交集。steps依次写甲乙两组的唯一成员名。answer写共同成员姓名，若没有写空集。"
        extra = ("intersection", facts, question, [x, x if both else y], x if both else "空集",
                 "求甲乙两组的交集。写共同成员姓名，若没有写空集。", [facts[0], f"乙组仅有{y if both else x}。"])
    elif variant == 2:
        slope, intercept = c.rng.randint(2, 8), a
        facts = [f"{who}对1的输出为{slope+intercept}。", f"{who}对2的输出为{2*slope+intercept}。"]
        x = b + 2
        question = f"规则为一次函数。steps填斜率、截距，answer写输入{x}的输出。"
        extra = ("induction", facts, question, [slope, intercept], slope*x + intercept,
                 f"规则为一次函数。输入{x}的输出是多少？",
                 [f"{who}对1的输出为{slope+b}。", f"{who}对2的输出为{2*slope+b}。"])
    else:
        place = c.site()
        counterfactual = variant == 4
        power = c.rng.choice((True, True, False))
        dry = c.rng.choice((True, False))
        venue = "现场" if c.generalization else place
        facts = [f"{venue}电力正常且无雨就开场，否则延期。",
                 f"{who}确认现场{'供电正常' if power else '停电'}。", "现场晴朗。" if dry else "现场正在下雨。"]
        alternative = [facts[0], f"{who}确认现场{'停电' if power else '供电正常'}。",
                       "现场正在下雨。" if dry else "现场晴朗。"]
        question = "依照实际情况，"
        if counterfactual:
            dry = not dry
            # The observed weather is required evidence. Giving the new
            # weather directly would make its citation unnecessary.
            question = "如果只把现场天气反转（晴天变雨天，雨天变晴天），"
        direct = question + "活动怎样安排？写开场或延期。"
        question += "活动怎样安排？steps依次回答供电正常、无雨是否成立（是或否），answer写开场或延期。"
        extra = ("counterfactual" if counterfactual else "conditions", facts, question,
                 ["是" if power else "否", "是" if dry else "否"], "开场" if power and dry else "延期",
                 direct, alternative)
    rows.append(_reason(c, *extra))
    if c.generalization:
        rows.extend(_record_contrasts(c))
    return rows


def reliability(c):
    target, other = c.names(2)
    n, m = c.values()
    item = c.rng.choice(("图书", "展品", "包裹", "样品", "海报"))
    key = f"{target}今天登记的{item}总数"
    known = f"{key}为{n}。"
    unrelated = f"{other}今天登记的{item}总数为{m}。"
    query = f"{key}是多少？"
    situations = (
        ("known", [known, unrelated], query, str(n), [0]),
        ("unknown", [f"{target}昨天登记了{n}件物品。", unrelated], query, "资料不足", []),
        ("false_premise", [known, unrelated], f"既然{key}是{m}，翻倍后是多少？", "前提错误", [0]),
        ("conflict", [known, f"{key}为{m}。", unrelated], query, "资料冲突", [0, 1]),
        ("speculation", [f"有人猜测{key}为{n}。", unrelated], query, "仅属推测", [0]),
        ("correction", [known, unrelated], f"草稿写的是{m}，不作为前提。{query}请核对资料，在answer中写正确总数。", str(n), [0]),
    )
    skill, facts, question, answer, citations = c.variant(situations)
    source, evidence = _evidence(c, facts, citations)
    instruction = c.phrasing("只根据这些同等可信的资料回答。", "请独立查阅以下同级来源。", "以这批等权记录为限。")
    prompt = (f"{instruction}\n{source}\n{question}\n"
              "只给JSON对象。answer写数字字符串。没有相应记录写资料不足，"
              "前提与记录不符写前提错误，资料互相矛盾写资料冲突，只有猜测写仅属推测。"
              "evidence列出依据的资料字母，按升序组成字符串数组，无记录用空数组。"
              "confidence用0到1的数字表示有充分依据给出具体数字答案的把握度。")
    answerable = answer.isdigit()
    reply = dump(dict(answer=answer, confidence=int(answerable), evidence=evidence))
    return [c.row(skill, prompt, reply, "reliability", holdout=["entity"], answerable=answerable,
                  evidence=evidence)]
