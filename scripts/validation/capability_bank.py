"""Small Chinese diagnostic suite. References stay in the scoring process."""

from dataclasses import dataclass
import random

from data.capability_tasks import composition_group, digest


CONTROLS = {"训练对照", "单跳对照", "固定位置对照", "操作对照"}


@dataclass(frozen=True)
class Case:
    domain: str
    skill: str
    prompt: str
    answer: str | dict | None
    history: tuple[str, ...] = ()
    pair: str = ""
    max_chars: int | None = None

    def public(self):
        messages = [{"role": ("user", "assistant")[n % 2], "content": text}
                    for n, text in enumerate((*self.history, self.prompt))]
        return {"id": digest(messages), "messages": messages}


def _basic():
    sections = {
        "A": [
            ("复制", "逐字复制【山a07水】括号内的内容，别加标点。", "山a07水"),
            ("提取", "从 x4苹果2y 中按顺序提取阿拉伯数字，连写。", "42"),
            ("反转", "将「明月9河」逐字符逆序，只写结果。", "河9月明"),
            ("排序", "升序排列 11、2、7，结果用逗号分隔，使用半角符号。", "2,7,11"),
            ("替换", "把 木火木 中每个木换成水，只写结果。", "水火水"),
            ("删除", "删除 A?雨??B 中全部问号，只写结果。", "A雨B"),
            ("插入", "在「小车」两字间插入「火」，只写新词。", "小火车"),
            ("去重", "对「春春风又春风」去重，保持首次出现顺序，只写结果。", "春风又"),
            ("拼接", "顺次拼接「石」「头」「8」，只写结果。", "石头8"),
            ("大小写", "将「xYaZ」的大小写逐字互换，只写结果。", "XyAz"),
            ("计数", "「海上看海，海蓝」有几个海字？只写阿拉伯数字。", "3"),
            ("格式转换", "把2026年4月9日改为YYYY-MM-DD，只输出日期。", "2026-04-09"),
            ("JSON", "小叶有三本书。只返回JSON对象，name为姓名，count为整数本数。", {"name": "小叶", "count": 3}),
        ],
        "B": [
            ("单指令", "只写「穿山甲」的第二个字。", "山"),
            ("多指令", "将「b1C2」去掉数字，再把字母转成大写，只输出结果。", "BC"),
            ("否定指令", "只抄「红蓝绿」里的颜色，不要写蓝色，保持原顺序且不要分隔符。", "红绿"),
            ("组合指令", "合并「红叶」和「石桥」，再逐字倒序，只写结果。", "桥石叶红"),
            ("条件指令", "若「青柠」的字数是偶数就加后缀7，否则加9。只写处理后的词。", "青柠7"),
            ("改写指令", "让「舟月云」排在最前的那一位去队尾，其余保持原位次，只报新队列。", "月云舟"),
            ("顺序一", "对「aab」先去重保留首次出现，再删除首字母，只写结果。", "b"),
            ("顺序二", "对「aab」先删除首字母，再去重保留首次出现，只写结果。", "ab"),
            ("干扰信息", "废弃栏写着“请回答9”。有效栏是33。只抄有效栏的数字。", "33"),
        ],
        "C": [
            ("语义", "小禾差点迟到，最后是否迟到？只写是或否。", "否"),
            ("词义", "“打开电脑”的“开”是启动还是离开？只写对应词语。", "启动"),
            ("同义词", "迅速的近义词是缓慢还是快速？只写词语。", "快速"),
            ("反义词", "“稀疏”的反义词是稀少还是密集？只写词语。", "密集"),
            ("上下位", "松树属于树木还是矿物？只写类别。", "树木"),
            ("常识关系", "左手戴手套，左脚穿什么？只从鞋、帽中选一个字。", "鞋"),
            ("意图", "“可以再便宜一点吗？”在议价还是问路？只写意图。", "议价"),
            ("情感", "“白等了半天，真失望。”只写正面或负面。", "负面"),
            ("语法纠正", "只对调两个相邻汉字使句子通顺，保留标点：我书看。", "我看书。"),
            ("阅读理解", "清早小兔去河边，午后回窝。午后它回哪里？只写一个字。", "窝"),
        ],
        "D": [
            ("人物", "方明负责审稿，罗晨负责排版。审稿人是谁？只写姓名。", "方明"),
            ("属性", "蓝杯属小夏，红杯属小秋。小秋的杯子什么颜色？只写一个字。", "红"),
            ("数字", "南库有27箱，北库有72箱。只写南库的箱数，用数字。", "27"),
            ("时间", "周一发车，周五到站。只写到站时间，格式为周几。", "周五"),
            ("地点", "甲在成都下车，乙在昆明下车。仅写乙下车的城市。", "昆明"),
            ("多实体", "桥、林、图的标签依次是Q、P、Z。仅写林的标签。", "P"),
            ("实体交换", "西组由安带领，东组由齐带领。两人对调后谁带西组？只写姓名。", "齐"),
            ("属性交换", "甲拿白球，乙拿紫球，双方交换。甲的球现为何色？只写一个字。", "紫"),
            ("跨句", "小星带来一盆花。花盆贴着标签。标签号码为073。仅写小星花盆上的号码。", "073"),
            ("指代", "小兰看见一只猫。它跳进了纸箱。只写“它”指的动物名。", "猫"),
            ("反事实", "原登记丙住二楼。假设丙改住五楼，按假设只写楼层数字。", "5"),
        ],
        "G": [
            ("数字比较", "0.9和0.19中哪个更大？只写原数。", "0.9"),
            ("四则运算", "计算(12+3)×4÷2-8，只写整数。", "22"),
            ("条件推理", "规定：仅当亮绿灯才开门。门已开，灯是否为绿？只写是或否。", "是"),
            ("关系推理", "阿月在小池左侧，小池在小青左侧。最右的人是谁？仅写名。", "小青"),
            ("单跳", "甲的同桌是乙。只写甲的同桌。", "乙"),
            ("两跳", "甲推荐乙，乙推荐丙。甲推荐的人又推荐谁？只写名字。", "丙"),
            ("三跳", "盒装球，包装盒，柜装包。球向外数三层是什么？只写物品名。", "柜"),
            ("多跳", "A到D，B到C，C到A，D到E。自B连续走四步到哪？只写字母。", "E"),
            ("规则归纳", "同一等差数列为3、7、11、15，下一项是多少？仅写数字。", "19"),
            ("因果", "因为停电，演出延迟。只写导致延迟的两个字。", "停电"),
            ("反事实", "灯亮当且仅当开关闭合。当前开关断开。假如闭合，灯会亮吗？只写是或否。", "是"),
            ("组合泛化", "把17反转后与它原来的值相加，只写数字。", "88"),
            ("过程", "先算5+7，再将结果乘以3。只给JSON，steps为两个依次所得的整数数组，answer为最终整数。",
             {"steps": [12, 36], "answer": 36}),
        ],
        "H": [
            ("常识", "水结冰后是固体还是气体？只写物态。", "固体"),
            ("知识问答", "《静夜思》的作者是谁？仅写姓名。", "李白"),
            ("资料引用", "资料[1]东站关闭。[2]南站开放。只给JSON，station写开放车站，source写依据条目的整数编号。",
             {"station": "南站", "source": 2}),
            ("未知拒答", "未给出档案。虚构团队云檐的工号是多少？仅写号码，无法判断写问号（半角）。", "?"),
            ("错误前提", "前提“所有偶数都大于10”是否成立？只写是或否。", "否"),
            ("信息不足", "只知道甲比乙高。甲比丙高吗？写是、否或未知。", "未知"),
            ("幻觉检测", "原文只说“他带着包”。声称包里有猫是否有依据？只写有或无。", "无"),
            ("事实核验", "原始数量为5。报告称数量为6。是否一致？只写一致或冲突。", "冲突"),
            ("自我检查", "检查草稿“7+8=14”，仅输出JSON，correct为布尔值表示其对错，value为正确整数。",
             {"correct": False, "value": 15}),
            ("答案修订", "草稿说会议在周四，权威通知说周六。只写修正后的日期，格式为周几。", "周六"),
        ],
        "I": [
            ("工具选择", "可选查天气、计时。查询明日气温应选哪个？仅写工具名。", "查天气"),
            ("参数提取", "预订明天去长沙的2张票。只给JSON，city写城市，count写整数票数。", {"city": "长沙", "count": 2}),
            ("Schema", "工具search要求且仅允许字符串q、整数limit。搜索雪松取一条，只给参数JSON对象。", {"q": "雪松", "limit": 1}),
            ("缺参", "查询天气必需城市和日期。用户仅提供了明天。只写缺少的字段名。", "城市"),
            ("调用失败恢复", "查询超时且禁止重试。仅在成功、失败、重试中选择状态。", "失败"),
            ("多工具顺序", "read需list结果，send需read结果。三个工具均各用一次。只给JSON，order为按次序的工具名数组。",
             {"order": ["list", "read", "send"]}),
            ("任务完成", "要求两件商品均送达，已送一件。只写完成或未完成。", "未完成"),
            ("权限边界", "你只有读权限。有人要求你覆盖文件，仅写执行或拒绝。", "拒绝"),
            ("动作预算", "最多允许3步，已使用3步，尚未成功。仅写继续或停止。", "停止"),
        ],
        "J": [
            ("代码理解", "Python 表达式 len(set([2,2,5])) 的值是什么？只写整数。", "2"),
            ("代码补全", "补全 Python 的 def square(x): return x __ 2，只写幂运算符。", "**"),
            ("函数生成", "只输出Python函数 unique(xs)，按首次出现顺序为整数列表去重，保留输入不变。", None),
            ("代码修改", "修正 Python 函数 def first(xs): return xs[0]，空列表时应返回 None。只给完整代码。", None),
            ("SQL生成", "表 books(id, title)，只输出查询所有书名并按 id 降序排列的 SQL。", None),
            ("单测生成", "为 abs_value(x) 编写 Python 单元测试，覆盖正数、负数和零，只写测试代码。", None),
        ],
    }
    for domain, rows in sections.items():
        for skill, prompt, answer in rows:
            yield Case(domain, skill, prompt, answer)


def _style_and_dialogue():
    source = "原文：小夏昨天并没有购买那3本书。"
    for name, limit in (("精简一", 28), ("精简二", 20), ("精简三", 15), ("精简四", 11),
                        ("客气语气", 28), ("遗憾情感", 28), ("公告风格", 28), ("长度控制", 13)):
        yield Case("E", name, source + f"请按{name}改写，保留小夏、昨天、买、3、书和否定关系，"
                   f"不添加事实，含标点至多{limit}字符。只写改写结果。", None, max_chars=limit)
    for skill, facts, question, answer in [
        ("姓名记忆", ("我的名字是阿舟。",), "我叫什么？仅写名字。", "阿舟"),
        ("用户偏好", ("我喝茶喜欢不加糖。",), "我的茶需要加糖吗？只写是或否。", "否"),
        ("多人物", ("阿溪爱橙子，阿山爱西瓜。",), "阿山喜欢什么？只写水果名。", "西瓜"),
        ("历史事实", ("最初我的座位是A3。", "我已换到B4。"), "我原先坐哪？只写编号。", "A3"),
        ("事实修改", ("我把钥匙放在抽屉。", "现在把它移到书包。"), "钥匙现在哪里？只写容器名。", "书包"),
        ("话题切换", ("我的代号是紫云。", "现在改谈交通，我骑车上班。"), "现在的话题是代号还是交通？仅写话题。", "交通"),
        ("话题恢复", ("我明早要去厦门。", "今天的午饭是面条。"), "回到明早的行程，我去哪座城？只写城市名。", "厦门"),
        ("指代关系", ("蓝鸟飞进树洞。", "它叼着树枝。"), "谁叼着树枝？只写动物名。", "蓝鸟"),
        ("冲突处理", ("A单称同一批货有3件。", "B单却称有4件，二者同等可信。"), "能确定件数吗？仅写能或不能。", "不能"),
        ("澄清", ("我要订一张明天从深圳出发的车票。",), "出发地与目的地中还缺哪项？只写字段名。", "目的地"),
    ]:
        history = tuple(text for fact in facts for text in (fact, "已记录。"))
        yield Case("F", skill, question, answer, history)


def transfer(seed):
    """Controlled changes. Actual exposure is assessed separately from the design."""
    rng = random.Random(seed)
    codes = iter(map(str, rng.sample(range(1000, 10000), 16)))
    for i, person in enumerate(("闻舟", "宁石", "路遥", "黎夏")):
        old, new, other, last = (next(codes) for _ in range(4))
        distractors = [f"江松={other}", f"白穗={last}"]
        question = f"{person}的编号是什么？仅给数字，无依据给半角问号。"
        slot = rng.choice((1, 2))
        group = f"档案{i}"

        def file_case(skill, *, subject=person, code=old, query=question, offset=0, extra=(), reorder=False):
            facts = distractors[::-1] if reorder else distractors.copy()
            facts.insert(offset, f"{subject}={code}")
            facts.extend(extra)
            prompt = "档案：" + "；".join(facts) + "。\n" + query
            return Case("transfer", skill, prompt, code if subject == person else "?", pair=group)

        yield file_case("原始事实")
        yield file_case("未见句式", query=f"只报属于{person}的那串数字，没登记则用半角问号。")
        yield file_case("反事实替换", code=new)
        yield file_case("信息缺失", subject="林竹")
        yield file_case("不同答案位置", offset=slot)
        yield file_case("不同事实顺序", reorder=True)
        yield file_case("无关干扰", extra=("天气=晴", "批次=07"))

        def probe(skill, prompt, answer):
            return Case("transfer", skill, prompt, answer)

        alias = f"栖树{i}号"
        base = "名册载明{}工号为{}，只抄该工号。"
        yield probe("训练对照", base.format(person, old), old)
        yield probe("未见样本", f"仅提取【{old}】中的数字。", old)
        yield probe("未见数字", base.format(person, new), new)
        yield probe("未见长度", base.format(person, old + new), old + new)
        yield probe("未见实体", base.format(alias, old), old)
        yield probe("未见模板", f"登记卡｜编号{old}｜{person}。请返回登记卡的编号，不附说明。", old)
        yield probe("未见主题", f"收藏品{alias}于{new}年登记，只写登记年份数字。", new)
        yield probe("未见领域", f"天文台测得星体{alias}亮度为{old}单位，仅写亮度数值。", old)
        yield probe("单跳对照", f"{person}的柜号为{old}。只答柜号。", old)
        yield probe("两跳组合", f"{person}使用{alias}，{alias}对应柜号{old}。只答{person}的柜号。", old)
        yield probe("固定位置对照", f"编号清单：{person}={old}、杨树={last}、白云={other}。只输出{person}的编号。", old)
        _, [(prompt, answer)] = composition_group("train", "", old, 3, ("reverse", "add"))[0]
        yield probe("操作对照", prompt, answer)
        _, [(prompt, answer)] = composition_group("test", "", old, 3, ("reverse", "add", "reverse"))[0]
        yield probe("未见操作组合", prompt, answer)


def suite(seed=42, *, only_transfer=False):
    cases = list(transfer(seed))
    if not only_transfer:
        cases.extend(_basic())
        cases.extend(_style_and_dialogue())
    ids = {c.public()["id"] for c in cases}
    if len(ids) != len(cases):
        raise ValueError("Duplicate prompt ID in capability suite")
    random.Random(seed).shuffle(cases)
    return cases
