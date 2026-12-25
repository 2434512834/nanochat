"""Conversational preferences. Mechanical checks never certify empathy."""

import re


def dialogue(c):
    lead, friend = c.names(2)
    event = c.rng.choice(("读书会", "摄影展", "工作坊", "分享会"))
    project = f"{lead}负责的第{c.index + 1}场{event}"
    site = c.site()
    feeling = c.rng.choice(("失落", "沮丧", "难过", "委屈"))
    start = f"我给{project}做的海报被退回了，有点{feeling}。我只想倾诉，先别给建议。"
    empathy = f"花了心思做的海报被退回来，确实让人{feeling}。我在听，你慢慢说。"
    ask = f"说出来舒服些了。现在给我两个解决{project}海报问题的办法，每行一个，用1.和2.编号。"
    ideas = f"1. 请{lead}标出海报上最需要调整的地方。\n2. 做两版不同的草图，先确认方向再细化。"
    advice = ["建议", "应该", "不如", "试试", "你可以", "你得", "最好", "先去", "1.", "2."]
    rows = []

    def add(skill, question, answer, bad, required, *, history=(), avoid=(), shape="reply"):
        rubric = dict(required=[list(group) for group in required], avoid=list(avoid), shape=shape)
        rows.append(c.row(skill, question, answer, scoring="rubric", history=history,
                          rubric=rubric, rejected=bad, holdout=["entity"], review_required=1))

    add("listen", start, empathy, f"你应该先去找{lead}，请他重新审核海报。",
        [("海报", "退回"), (feeling, "不好受", "难受"), ("听", "慢慢说", "陪你")], avoid=advice)
    add("intent_change", ask, ideas, empathy, [(lead, "反馈", "意见"), ("草图", "方案", "版本", "修改")],
        history=(start, empathy), shape="two")

    kind = c.variant(("small_talk", "clarify", "resume_topic", "adapt_feedback", "resolved", "unresolved"))
    if kind == "small_talk":
        add(kind, f"{project}结束后，我和{friend}在{site}看到了彩虹。随便聊聊吧，接着问我一句。",
            f"在{site}碰到彩虹，真是个惊喜！你们当时最先看到的是哪种颜色？",
            "请提供具体的任务要求。", [("彩虹",), (site, friend)], shape="question")
    elif kind == "clarify":
        add(kind, f"我想给{project}写一则邀请，还没定时间和地点。请先用一个问题问清楚。",
            f"这场{event}准备安排在什么时间、什么地点？", f"欢迎大家明天来{site}参加{event}！",
            [("时间", "何时", "哪天"), ("地点", "哪里", "哪儿")], avoid=(site, "明天"), shape="question")
    elif kind == "resume_topic":
        history = (f"{project}的海报要突出{site}，帮我记一下。", f"记下了，海报要突出{site}。",
                   f"换个话题，{friend}刚收养了一只猫。", "新成员来了！小猫叫什么名字？")
        add(kind, f"先不聊猫了，回到{project}。刚才说海报要突出什么？",
            f"海报要突出{site}。", f"我们在聊{friend}的小猫。", [(site,)], avoid=("猫",), history=history)
    elif kind == "adapt_feedback":
        add(kind, f"{project}的办法太长了。只保留第一条，写成给{lead}的短信，含名字，不超过25字。",
            f"{lead}，请标出海报最需要改的地方。", ideas, [(lead,), ("海报",), ("改", "调整")],
            history=(start, empathy, ask, ideas), avoid=("草图", "1.", "2."), shape="brief")
    elif kind == "resolved":
        add(kind, f"{project}的海报已经通过了，问题解决了，谢谢！不用再提建议或追问。",
            "太好了，恭喜海报通过！", "那你可以再试试另一版。还有什么问题吗？",
            [("恭喜", "太好", "真好", "高兴")], history=(start, empathy, ask, ideas), avoid=advice + ["？", "?"])
    else:
        add(kind, f"{project}的海报只改好了标题，配色还没通过。请就未解决的部分追问一句。",
            "配色方面，对方希望换成哪些颜色？", "都解决了，恭喜你！",
            [("配色", "颜色", "色调")], history=(start, empathy, ask, ideas),
            avoid=("都解决", "恭喜"), shape="question")
    return rows


def score(rubric, text):
    """Check requested form and topic cues. Human review is mandatory even at 1."""
    text = text.strip() if isinstance(text, str) else ""
    relevant = all(any(word in text for word in words) for words in rubric["required"])
    constraints = not any(word in text for word in rubric["avoid"])
    shape = rubric["shape"]
    if shape == "two":
        pair = re.fullmatch(r"1\. *([^\r\n]+)\r?\n2\. *([^\r\n]+)", text)
        form = (pair is not None and all(part.strip() for part in pair.groups())
                and pair[1].strip() != pair[2].strip() and not re.search(r"[3-9]\.", text))
    elif shape == "question":
        form = text.endswith(("？", "?")) and text.count("?") + text.count("？") == 1
    elif shape == "brief":
        form = len(text) <= 25 and len(text.splitlines()) == 1
    elif shape == "reply":
        form = bool(text)
    else:
        raise ValueError("Unknown dialogue shape")
    return dict(reward=float(relevant and constraints and form), relevance=float(relevant),
                constraints=float(constraints), format=float(form), review_required=1.)
