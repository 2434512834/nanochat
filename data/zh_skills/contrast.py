"""Limited edits, held-out wording and one-character contrasts."""

from .precision_data import WORDS, gold

# Each pair removes one character without changing the requested operation.
PAIRS = [
    ("copy", "照原样返回", "按原样返回", "照原样发回", "照原样复制"),
    ("upper", "字母都改成大写", "英文都改为大写", "字母都转成大写", "字母都变为大写"),
    ("lower", "字母都改成小写", "英文都改为小写", "字母都转成小写", "字母都变为小写"),
    ("drop_digits", "删掉全部数字", "删掉半角数字", "删掉所有数字", "删掉所有的数字"),
    ("spaces", "删掉全部空格", "删掉半角空格", "删掉所有空格", "删掉普通空格"),
    ("width", "全角改为半角", "全角变为半角", "全角换为半角", "全角转换为半角"),
    (
        "simplified",
        "繁体字转为简体",
        "繁体字改为简体",
        "繁体字换为简体",
        "繁体字变为简体",
    ),
]
OMIT = "照按", "都", "都", "掉", "掉", "为", "为"


def generate(d, s, k, p):
    name, _, _, _, site, item, *_ = p

    def add(op, cmd, text, case):
        d(
            17,
            "1 3 8 18 19 20 24 25",
            cmd + "\n原文：" + text,
            gold([op], text, s),
            True,
            plan=[op],
            case=case,
        )

    if k == 0:
        # Neutral return instruction is shared by every class.
        for j, op in enumerate(WORDS):
            from .precision_data import SCRIPT

            x = f"{name} a{s + 10}{j}B"
            if op == "simplified":
                x = SCRIPT[s][0] + f" S{s}"
            if op == "lines":
                x += f"\n{site}\n" + x
            if op == "width":
                x += "ＸＹＺ"
            if op == "nfc":
                x += " Cafe\u0301"
            add(op, WORDS[op].split()[s] + "，只返回结果", x, "中性后缀")
        for j, cmd in enumerate(
            ("倒序返回", "反向返回", "按可见字符倒序返回", "按字素簇逆序排列")
        ):
            add("reverse", cmd, f"{site} Q{j + 31}y", "动词对照")
        for j, cmd in enumerate(
            (
                "原封不动抄一遍",
                "照抄",
                "一字不改地复制",
                "一字不改地照抄",
                "原封不动抄写",
                "原样照抄",
            )
        ):
            add("copy", cmd, f"{site} / {name}  {j}a", "动词对照")
        for j, cmd in enumerate(
            (
                "一字不改地输出",
                "一字不改地返回",
                "照原样抄一遍",
                "原封不动重复",
                "原样抄写",
                "按原样抄写",
            )
        ):
            add("copy", "请" + cmd, f"{name} [{j}] {item}", "动词对照")
    for j, (op, *choices) in enumerate(PAIRS):
        from .precision_data import SCRIPT

        x = f"{site} X{s + 20}g · {item}"
        if op == "simplified":
            x = SCRIPT[s][0] + f" P{s}"
        if op == "width":
            x = f"Ｐ{s}Ｈ {site}"
        idx = s % 2 if k == 0 else k + 1
        cmd = choices[idx]
        deletion = next(c for c in OMIT[j] if c in cmd)
        for v in (cmd, cmd.replace(deletion, "", 1)):
            add(
                op,
                ("帮我", "麻烦你", "我想让你")[k] + v + "，只给结果",
                x,
                "少一字对照",
            )
