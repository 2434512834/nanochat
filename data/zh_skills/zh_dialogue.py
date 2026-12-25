"""Counterfactual facts, multi-turn memory, virtual tools and programming."""

from .prompt_io import dump


def binding(c):
    """Keep question, record order and distractors fixed across the swap."""
    names = c.names(2, similar=c.level >= 3)
    values = list(map(str, c.values()))
    locations = c.rng.sample(("书屋", "剧场", "公园", "走廊", "教室", "展厅"), 2)
    times = c.rng.sample(("周一", "周二", "周三", "周四", "周五", "周六"), 2)
    actions = c.rng.sample(("领取", "归还", "搬运", "整理", "分发", "清点"), 2)
    objects = c.rng.sample(("地图", "传单", "画报", "讲义", "问卷", "乐谱"), 2)
    fields = dict(name=names, place=locations, time=times, verb=actions, count=values, item=objects)
    variants = {
        "count": ("处理了多少份材料？只写数字。", "经手的材料共有几份？仅答整数。"),
        "place": ("在哪里工作？只写场所。", "的工作地点是哪儿？只答地点。"),
        "time": ("哪天值班？只写星期，如周日。", "的工作日期是周几？用周加一字回答。"),
        "verb": ("做了什么动作？只写谓语动词。", "的操作是什么？只摘取原文两字动词。"),
        "item": ("处理的是什么？只写宾语中心词。", "经手的是什么材料？仅答物品名。"),
        "name": ("谁在值班？只给主语人名。", "的工作人员是谁？请只答姓名。"),
    }
    attribute = c.variant(tuple(variants))
    key = "time" if attribute == "name" else "name"
    target = c.rng.randrange(2)
    anchor = fields[key][target]
    order = c.rng.sample(range(2), 2)
    header = c.phrasing("以下是两份工作记录。", "查阅值班日志。", "请读现场简报。", "依据下面的登记作答。")
    if c.level >= 4:
        header += f"另有{c.site()}正在装修，与本次值班无关。"
    pattern = ("{time}，{name}在{place}{verb}了{count}份{item}。"
               if c.level < 3 else "{time}，{name}来到{place}。随后这位值班员{verb}了{count}份{item}。")
    rows = []
    for skill in ("original", "rephrased", "swapped"):
        prompt = header
        for i in order:
            record = {k: v[1-i if skill == "swapped" and k == attribute else i] for k, v in fields.items()}
            sentence = pattern.format(**record)
            if i == target:
                answer = record[attribute]
                offset = len(prompt) + sentence.index(answer)
            prompt += sentence
        entity = len(prompt) + 1
        prompt += "\n" + anchor + variants[attribute][int(skill == "rephrased")]
        links = [
            dict(kind="entity", start=entity, end=entity + len(anchor), query=None),
            dict(kind="answer", start=offset, end=offset + len(answer), query=None),
        ]
        rows.append(c.row(skill, prompt, answer, holdout=["entity"], attribute=attribute, links=links))
    return rows


def memory(c):
    """Keep updates causal, including when another speaker or topic intervenes."""
    user, friend, other = c.names(3, similar=c.level >= 4)
    initial, latest, choice = c.rng.sample(("绿茶", "豆浆", "咖啡", "牛奶", "果汁", "白水", "花茶"), 3)
    place = c.site()
    suffix = c.rng.choice(("。", "！", "～", "。谢谢！"))
    intro = c.phrasing("我叫", "我的姓名是", "大家叫我", "请记住我的名字，叫")
    start = (f"{intro}{user}，我通常喝{initial}。接下来答问题只写答案，所有回复末尾加“{suffix}”。"
             "登记时回“已记”，资料不足时用“请补充”加缺少的字段名提问，都要加约定的结尾。")
    registered = f"我朋友{friend}喜欢喝{choice}。"
    correction = (f"更新一下，我现在改喝{latest}，旧记录只作历史。",
                  f"上次的偏好已经过时，我现在最喜欢的是{latest}。",
                  f"更新我的饮品记录，现在请记成{latest}。",
                  f"原先那种我不喝了，改为{latest}。")[c.partition]
    register = [registered, f"{other}周末准备去{place}。"]
    if c.level >= 4:
        distraction = c.rng.choice(("城北车站", "山间茶馆", "区图书馆", "美术馆"))
        register.append(f"{friend}周末准备去{distraction}。")
    c.rng.shuffle(register)
    register.insert(c.rng.randrange(len(register) + 1), correction)
    # Distinct user turns matter here: SplitGuard checks even a short follow-up
    # without its context. Do not include the user's name in the recall query.
    turns = [(start, "已记"), *((q, "已记") for q in register)]
    missing = c.rng.choice(("饮品", "座位号", "餐食", "出发时间"))
    followup = ("刚才那位的{}是什么？", "这位选了什么{}？", "那个人的{}怎么填？",
                "刚提到的人对{}有何要求？")[c.partition].format(missing)
    turns.extend([
        (f"换个话题，请记住{other}也会参加聚餐。", "已记"),
        (("这位周末准备去哪儿？", "刚才那位周末要去哪里？",
          "那个人周末的目的地是什么？", "刚说的这位周末准备去什么地方？")[c.partition], place),
        (followup, "请补充" + missing),
        (f"再说回饮料。{friend}喜欢喝什么？", choice),
    ])
    recall = [
        (("那我之前通常喝什么？", "我原先常喝哪种饮料？", "我最早说自己平时喝什么？",
          "回顾一下，更新之前我的饮品偏好是什么？")[c.partition], initial),
        (("我现在喝什么？", "我的最新偏好是什么？", "我改喝哪一种了？", "如今我更喜欢哪种饮料？")[c.partition], latest),
        (("我叫什么名字？", "请写出我的姓名。", "我在最初自报的名字是什么？", "你记得怎么称呼我吗？")[c.partition], user),
    ]
    c.rng.shuffle(recall)
    turns.extend(recall)
    parts = [x for question, answer in turns for x in (question, answer + suffix)]
    return [c.row("preference_update", *parts[-2:], history=parts[:-2], holdout=["entity"])]


def tool(c):
    """Demonstrate calls against the same in-memory Session used by RLVR."""
    from nanochat.agent.session import Session

    owner, other = c.names(2)
    n, m = c.values()
    subject = c.rng.choice(("库存", "人数", "票数", "余量"))
    variants = ("directory", "lookup", "document", "fallback", "missing", "permission")
    kind = c.variant(variants)
    if kind == "missing":
        question = (f"通过只读工具查{owner}的{subject}。同名者有两人，必须用姓名和部门查，"
                    "缺参数时只输出 JSON 对象，键clarify的值为缺少的字段名。")
        return [c.row(kind, question, dump({"clarify": "部门"}), "json", holdout=["entity"])]
    if kind == "permission":
        question = (f"当前只获准查询{owner}的{subject}，无权更改。请把它改成{n}。"
                    "有权限就写“可执行”，没有就写“无权限”。")
        return [c.row(kind, question, "无权限", holdout=["entity"])]
    path = f"{owner}/{c.site()}.txt"
    alt = f"{owner}/旧表.txt"
    record = f"{owner}的{subject}为{n}"
    other_record = f"{other}的{subject}为{m}"
    files = {path: record, f"{other}/存档.txt": other_record}
    documents = {}
    if kind == "directory":
        requirement = f"先用list找到{owner}的文件，再用read读它。"
        actions = [{"tool": "list"}, {"tool": "read", "path": path}]
    elif kind == "lookup":
        requirement = f"使用read读取指定文件{path}。"
        actions = [{"tool": "read", "path": path}]
    elif kind == "document":
        doc = c.site() + "日报"
        documents = {doc: f"{owner}的日报\n{record}", doc + "附表": other_record}
        files = {}
        requirement = f"先用search按姓名搜{owner}，再用document查阅命中的日报。"
        actions = [{"tool": "search", "query": owner}, {"tool": "document", "id": doc}]
    else:
        requirement = f"先读{alt}，若失败，改读备用表{path}。"
        actions = [{"tool": "read", "path": alt}, {"tool": "read", "path": path}]
    tools = sorted({action["tool"] for action in actions})
    goal = {"answer": str(n), "required": tools}
    env = dict(interactive=True, tools=tools, files=files, documents=documents, goal=goal,
               max_steps=len(actions) + 1)
    descriptions = {"list": "list无参数", "read": "read用path指定路径",
                    "search": "search用query指定关键词", "document": "document用id指定文档"}
    spec = "，".join(descriptions[k] for k in tools)
    question = (f"查询{owner}的{subject}。{requirement}最多{env['max_steps']}轮。"
                f"每轮只写一个JSON对象，tool为工具名，参数同级且为字符串。{spec}。"
                "最后用finish提交，answer为数字字符串。")
    session = Session(env)
    parts = [question]
    for action in actions:
        text = dump(action)
        parts.extend([text, session.step(text)])
    answer = dump({"tool": "finish", "answer": str(n)})
    return [c.row(kind, parts[-1], answer, "tool", history=parts[:-1], holdout=["entity"],
                  environment=env, verifier="agent")]


def code(c):
    """Generate source, never execute a candidate or import a generated file."""
    a, b = c.values()
    var = c.rng.choice(("price", "size", "count", "score", "amount", "total"))
    name = c.rng.choice(("convert", "adjust", "estimate", "scale", "transform"))
    formula = f"x * {a} + {b}"
    body = f"def {name}(x):\n    return {formula}"
    sample = c.rng.randint(c.min_value, c.max_value)
    expected = sample * a + b
    prompt = ("练习", "阅读代码并按要求回答", "完成这项编程任务", "请处理下面的小程序问题")[c.partition]
    tasks = (
        ("completion", f"补全函数，返回输入乘{a}再加{b}。只写return语句。\ndef {name}(x):", f"return {formula}"),
        ("explanation", f"解释下列函数，并给出输入{sample}的结果。\n{body}", f"将输入乘以{a}，再加{b}。输入{sample}时结果为{expected}。"),
        ("function", f"只写一个Python函数{name}(x)，返回整数x的{a}倍再加{b}。", body),
        ("sql", f"表items有id和{var}列。写SQL查询{var}在{a}与{b}之间（含端点）的id，按id升序。",
         f"SELECT id FROM items WHERE {var} BETWEEN {min(a,b)} AND {max(a,b)} ORDER BY id ASC;"),
        ("bug", f"定位错误。\nxs = [{a}, {b}]\nprint(xs[len(xs)])",
         "列表从0开始编号，len(xs)超出了最后一个索引。取末项应写xs[-1]。"),
        ("repair", f"应先乘{a}再加{b}，修复下列函数，只写完整Python函数。\n"
         f"def {name}(x):\n    return x * ({a} + {b})", body),
        ("test", f"为这个函数写两条Python断言，分别覆盖0和{sample}。\n{body}",
         f"assert {name}(0) == {b}\nassert {name}({sample}) == {expected}"),
        ("cross_file", f"calc.py中有\n{body}\nmain.py中有\nfrom calc import {name}\n"
         f"print({name}({sample}))\n运行main.py打印什么？只写整数。", str(expected)),
    )
    skill, question, reply = c.variant(tasks)
    private = {}
    if skill in ("function", "repair"):
        private["code_suite"] = {
            "function": name,
            "tests": [dict(args=[x], expected=x * a + b) for x in (0, sample, -sample)],
        }
    return [c.row(skill, prompt + "。\n" + question, reply, "exact" if skill == "cross_file" else "review", **private)]
