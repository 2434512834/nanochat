"""Chinese requirements and workplace writing. Only messages belong in SFT.

Structured changes can be checked completely. For free prose the reward measures
the requested layout and local facts only. Fluency, tone and meaning need review.
"""
import re

from nanochat.training_routes.admission import parse_training_row
from .prompt_io import dump


def _numbers(text):
    return sorted(re.findall(r"[+-]?\d+(?:\.\d+)?", text))


def _brief(c, skill, prompt, sections, mistake, *, history=(), forbidden=()):
    """Bind facts to individual sections so moving a figure changes the score."""
    labels, lines, checks = [], [], []
    for label, body, terms in sections:
        labels.append(f"【{label}】")
        lines.append(labels[-1] + body)
        checks.append(dict(label=label, terms=list(terms), numbers=_numbers(body)))
    prompt += ("\n依次写" + "、".join(labels) + "，每栏一行，栏名含括号，后接不超过80字的正文。"
               "沿用材料中的关键词和单位，数值用阿拉伯数字，不加其他内容。")
    answer = "\n".join(lines)
    rejected = answer.replace(*mistake, 1)
    if rejected == answer:
        raise ValueError("Missing negative example anchor")
    return c.row(skill, prompt, answer, "rubric", history=history, holdout=["entity"],
                 rubric=dict(kind="brief", sections=checks, forbidden=list(forbidden)),
                 rejected=rejected)


def _score_brief(rubric, text):
    sections = rubric["sections"]
    lines = text.strip().splitlines()
    fields = [re.fullmatch(r"【([^【】]+)】([^【】]{1,80})", line) for line in lines]
    layout = len(fields) == len(sections) and all(
        match and match[1] == section["label"] and match[2].strip()
        for match, section in zip(fields, sections)
    )
    facts, consistent = 0., False
    if layout:
        bodies = [match[2] for match in fields]
        facts = sum(all(term in body for term in section["terms"])
                    for body, section in zip(bodies, sections)) / len(sections)
        consistent = (all(_numbers(body) == section["numbers"]
                          for body, section in zip(bodies, sections))
                      and not any(term in text for term in rubric["forbidden"]))
    return dict(format=float(layout), facts=facts, constraints=float(consistent),
                reward=facts * consistent, review_required=1.)


def _score_change(policy, text):
    """Recompute the three boundary cases, independently of the demonstration."""
    failure = dict(format=0., facts=0., constraints=0., reward=0., review_required=0.)
    try:
        reply = parse_training_row(text)
    except (ValueError, RecursionError):
        return failure
    tests = reply.get("验收")
    if (reply.keys() != {*policy, "验收"} or type(reply["上限"]) is not int
            or any(not isinstance(reply[key], str) for key in policy if key != "上限")
            or not isinstance(tests, list) or len(tests) != 3
            or any(not isinstance(pair, list) or len(pair) != 2
                   or type(pair[0]) is not int or not isinstance(pair[1], str) for pair in tests)):
        return failure
    facts = sum(reply[key] == value for key, value in policy.items()) / len(policy)
    limit = policy["上限"]
    correct = sum(n == limit + i - 1 and result == (
        "允许提交" if n <= limit else policy["超限"]
    ) for i, (n, result) in enumerate(tests)) / 3
    return dict(format=1., facts=facts, constraints=correct, reward=facts * correct,
                review_required=0.)


def score(rubric, text):
    if not isinstance(text, str) or len(text) > 2048:
        text = ""
    if rubric["kind"] == "brief":
        return _score_brief(rubric, text)
    if rubric["kind"] == "change":
        return _score_change(rubric["policy"], text)
    raise ValueError("Unknown professional writing rubric")


# Use the same inclusive limit and boundary semantics as requirements_agent,
# without taking any examples or inferred state from its evaluation fixtures.
_FEATURES = (
    ("策展人", "登记展品", "件", "编制展品目录"),
    ("班主任", "申领教材", "本", "安排新生领书"),
    ("志愿者", "预留座位", "个", "为来宾安排座位"),
    ("编辑", "提交插图", "张", "完成排版"),
    ("店员", "打印价签", "张", "更新货架标价"),
    ("领队", "借用耳机", "副", "组织语音导览"),
)


def requirements(c):
    """One ticket, three decisions. Never label the superseded draft as a repair."""
    owner, = c.names(1)
    actor, action, unit, benefit = c.rng.choice(_FEATURES)
    excess = c.rng.choice(("拒绝整单", "提示拆分提交", "转人工审核"))
    first, second, limit, new = c.rng.sample(range(2, 50), 4)
    reason = c.variant(("缺失", "冲突"))
    evidence = ("需求稿没有给出单次上限。" if reason == "缺失" else
                f"两份同级材料分别写每次最多{first}{unit}和{second}{unit}，没有优先级。")
    background = f"{actor}要{action}，以便{benefit}。每次按正整数提交，超限时{excess}。"
    question = (f"产品负责人是{owner}。{background}{evidence}"
                "只向负责人问一个问题，点名对方，说明哪个操作的上限缺失或冲突，问清数量和单位，"
                "暂不写具体数字或拟定规则。")
    ask = _brief(c, "clarify_missing" if reason == "缺失" else "clarify_conflict", question, [
        ("澄清", f"{owner}，{action}的单次上限{reason}，请确认每次最多可提交多少{unit}？",
         (owner, action, "上限", reason, unit, "？")),
    ], (f"多少{unit}", f"{first}{unit}"), forbidden=["冲突" if reason == "缺失" else "缺失"])
    request = (f"{owner}确认每次最多{limit}{unit}，等于上限允许提交。请写精简 PRD，"
               "用第一人称写明角色、操作和目的，列出单次上限及超限处理。"
               "验收依次写上限减一、等于上限、上限加一，格式为数量带单位、箭头→和预期。"
               "合规结果写“允许提交”，超限沿用原文。")
    prd = _brief(c, "prd", request, [
        ("用户故事", f"作为{actor}，我希望{action}，以便{benefit}。", (actor, "我", action, benefit)),
        ("业务规则", f"每次最多{limit}{unit}，超限时{excess}。", (f"每次最多{limit}{unit}", excess)),
        ("验收", f"{limit-1}{unit}→允许提交，{limit}{unit}→允许提交，{limit+1}{unit}→{excess}。",
         (f"{limit-1}{unit}→允许提交", f"{limit}{unit}→允许提交", f"{limit+1}{unit}→{excess}")),
    ], (f"{limit}{unit}→允许提交", f"{limit}{unit}→{excess}"),
        history=tuple(m["content"] for m in ask["messages"]))

    # The earlier limit was correct when recorded. Only the final user turn
    # supplies an approved change. Keep every other field stable.
    initial = f"{owner}的原始需求如下。{background}每次最多{limit}{unit}。请复述现行规则。"
    previous = f"{actor}每次{action}最多{limit}{unit}，超限时{excess}。"
    amended = f"严格少于{new+1}{unit}" if c.level >= 3 else f"最多{new}{unit}"
    change = (f"{owner}已批准更正，单次改为{amended}，其余不变。请更新业务规则并重算验收。"
              "只返回 JSON 对象，键为角色、操作、上限、单位、超限、验收。上限填允许提交的最大整数，"
              "其余文字沿用原文。验收填三组[整数数量,预期]，按新上限减一、等于、加一排列，"
              "合规写“允许提交”，超限写处置原文。")
    policy = dict(角色=actor, 操作=action, 上限=new, 单位=unit, 超限=excess)

    def document(n):
        cases = [[n-1, "允许提交"], [n, "允许提交"], [n+1, excess]]
        return dump({**policy, "上限": n, "验收": cases})

    revision = c.row("amendment", change, document(new), "rubric", history=(initial, previous),
                     rubric=dict(kind="change", policy=policy), rejected=document(limit),
                     holdout=["entity"])
    return [ask, prd, revision]


def _product(c, owner, site, n):
    return _brief(c, "product", f"{site}的讲解员想在导览前看到报名人数，以便准备耳机。"
                  f"{owner}要求达到{n}人时提醒补货，未达到时不提醒。写一个用户故事和两条相邻边界验收。", [
        ("用户故事", f"作为{site}的讲解员，我希望导览前看到报名人数，以便准备耳机。",
         (site, "讲解员", "报名人数", "耳机")),
        ("验收", f"报名{n-1}人时不提醒，报名{n}人时提醒补货。", (f"{n-1}人时不提醒", f"{n}人时提醒补货")),
    ], (f"{n}人时提醒", f"{n}人时不提醒"))


def _engineering(c, owner, site, n):
    path = f"/venues/{n}/events"
    return _brief(c, "engineering", f"帮{owner}写{site}的活动查询接口文档。GET {path}，"
                  "参数 date 必填，格式 YYYY-MM-DD。成功返回 200 和活动数组 events，缺参返回 400 和 MISSING_DATE。", [
        ("请求", f"GET {path}，查询{site}的活动。", (f"GET {path}", site)),
        ("参数", "date 必填，格式为 YYYY-MM-DD。", ("date", "必填", "YYYY-MM-DD")),
        ("成功", "200，events 为活动数组。", ("200", "events", "数组")),
        ("缺参", "400，错误码为 MISSING_DATE。", ("400", "MISSING_DATE")),
    ], ("MISSING_DATE", "UNKNOWN_DATE"))


def _testing(c, owner, site, n):
    return _brief(c, "testing", f"{owner}在{site}测试报名表。人数须为正整数，最多{n}人，"
                  "合规显示“提交成功”，人数超限显示“名额不足”，空值显示“请填写人数”。"
                  "每个用例用“输入→预期”格式，数字带单位。", [
        ("恰好满员", f"{n}人→提交成功", (f"{n}人→提交成功",)),
        ("超出一人", f"{n+1}人→名额不足", (f"{n+1}人→名额不足",)),
        ("空值", "留空→请填写人数", ("→请填写人数",)),
    ], ("名额不足", "提交成功"))


def _office(c, owner, site, n):
    when = c.rng.choice(("周二", "周四", "周五"))
    return _brief(c, "office", f"整理会议纪要。会场定在{site}，共{n}人，由{owner}在{when}前确认座位。"
                  "餐费预算未定，暂不报价。提炼决议、负责人和截止时间、待定事项。", [
        ("决议", f"确定在{site}开会，参会人数为{n}人。", (site, f"{n}人")),
        ("行动项", f"{owner}在{when}前确认座位。", (owner, f"{when}前", "座位")),
        ("待定", "餐费预算未定。", ("餐费", "未定")),
    ], ("未定", "已定"), forbidden=["已定"])


def _commerce(c, owner, site, n):
    return _brief(c, "commerce", f"{owner}询问{site}纪念册能否寄送。每本{n}元，目前仅支持到店自提。"
                  "请以客服口吻称呼顾客，答复单价和取货方式，不承诺配送。", [
        ("称呼", f"{owner}，您好！", (owner, "您好")),
        ("价格", f"{site}纪念册每本{n}元。", (site, "纪念册", f"每本{n}元")),
        ("取货", "目前仅支持到店自提，感谢理解。", ("仅支持到店自提",)),
    ], ("仅支持到店自提", "支持免费配送"), forbidden=["免费配送", "包邮"])


def _marketing(c, owner, site, n):
    return _brief(c, "marketing", f"为{site}拟一份摄影课推广方案。对象为摄影新手，限{n}人，"
                  f"由{owner}在社群发布。写一句邀请语，再列发布安排。避免绝对化承诺。", [
        ("邀请语", f"摄影新手，来{site}一起练构图吧！摄影课限{n}人。", ("摄影新手", site, f"限{n}人")),
        ("发布安排", f"由{owner}在社群发布摄影课邀请。", (owner, "社群", "摄影课")),
    ], ("一起练构图", "保证学会"), forbidden=["保证学会", "全网第一", "包会"])


def _education(c, owner, site, n):
    size = c.rng.randrange(2, 6)
    return _brief(c, "education", f"在{site}的数学课上，{owner}把{size}盒、每盒{n}张卡片的总数"
                  f"算成了{n+size}张。点名说明加法错在哪里，用乘法列式订正，最后出一道多一盒的练习，不给答案。", [
        ("诊断", f"{owner}，加法把盒数和每盒张数相加了，求总张数应使用乘法。", (owner, "加法", "乘法")),
        ("订正", f"{size}×{n}={n*size}张。", (f"{size}×{n}={n*size}",)),
        ("练习", f"{size+1}盒卡片，每盒{n}张，一共多少张？", (f"{size+1}盒", f"每盒{n}张", "？")),
    ], (f"={n*size}张", f"={n+size}张"))


def _analysis(c, owner, site, n):
    gain = c.rng.randrange(1, n)
    return _brief(c, "analysis", f"给{owner}写{site}到访简报。上周{n}人，本周{n+gain}人。"
                  "先比较两周，再报告净增人数。缺少原因资料，标注原因待核实。", [
        ("概况", f"{site}上周{n}人，本周{n+gain}人。", (site, f"上周{n}人", f"本周{n+gain}人")),
        ("变化", f"本周净增{gain}人。", (f"净增{gain}人",)),
        ("说明", "增长原因待核实。", ("原因待核实",)),
    ], (f"净增{gain}", f"净增{gain+1}"))


def _fiction(c, owner, site, n):
    token = c.rng.choice(("铜钥匙", "旧车票", "蓝纽扣"))
    return _brief(c, "fiction", f"{owner}在{site}捡到了{n}号信封。请续写一个微型故事，"
                  f"写他拆信发现{token}的场景，以一句关于寄信人的疑问收尾，不揭示答案。", [
        ("场景", f"{site}的灯灭了。{owner}拆开{n}号信封，一枚{token}滑进掌心。",
         (site, owner, f"{n}号信封", token)),
        ("悬念", "寄信人怎么知道他今晚会来这里？", ("寄信人", "？")),
    ], (token, "照片"))


def _operations(c, owner, site, n):
    hour = c.rng.randrange(9, 18)
    return _brief(c, "operations", f"替{owner}发布维护公告。{site}周三{hour}点开始升级预约系统，"
                  f"持续{n}分钟。暂停新增预约，已有预约仍有效。请写明恢复时刻和联系人。", [
        ("维护窗口", f"{site}预约系统周三{hour}点开始升级，预计{hour}点{n}分恢复。",
         (site, f"周三{hour}点", f"{hour}点{n}分恢复")),
        ("影响", "暂停新增预约，已有预约仍有效。", ("暂停新增预约", "已有预约仍有效")),
        ("联系人", owner, (owner,)),
    ], ("已有预约仍有效", "已有预约失效"))


_WRITERS = (_product, _engineering, _testing, _office, _commerce, _marketing,
            _education, _analysis, _fiction, _operations)


def writing(c):
    writer = c.variant(_WRITERS)
    owner, = c.names(1)
    return [writer(c, owner, c.site(), c.rng.randint(4, 59))]
