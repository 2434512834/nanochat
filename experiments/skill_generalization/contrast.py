"""Counterfactual instruction blocks, keeping sample count and answers fixed."""

import argparse
import random
import re
from pathlib import Path

from addition import build
from lab import run, vocab_for
from phrasing import HOLD, arms

VERBS = [
    ["复制", "原样抄写", "照抄", "按原样返回", "原样输出", "原样写出"],
    ["倒序输出", "倒序写出", "逆序", "反向输出", "倒着抄写", "反过来写"],
    ["取首字符", "写出首位", "取第一位", "写首字符", "返回首位", "只取第一位"],
    ["取末字符", "写出末位", "取最后一位", "写末字符", "返回末位", "只取最后一位"],
]


def make():
    base, rich = arms()
    r = random.Random(9361)
    rows = []
    used = {template for group in HOLD for template in group}
    from commands import FORMS

    used.update(t for group in FORMS for t in group[3:])
    for j in range(0, len(base["train"]), 4):
        block = base["train"][j : j + 4]
        value = block[0][1]
        while True:
            prefix = r.choice(["", "请", "请你", "帮我", "请帮我", "麻烦"])
            suffix = r.choice(
                [
                    "。",
                    "给我",
                    "给我吧",
                    "谢谢",
                    "即可",
                    "给我。",
                    "发给我",
                    "吧",
                    "就行",
                    "给的我",
                ]
            )
            if r.randrange(2):
                forms = [prefix + r.choice(v) + "{}" + suffix for v in VERBS[:2]]
                forms.extend(
                    prefix
                    + r.choice(["取", "写出", "返回"])
                    + "{}的"
                    + r.choice(part)
                    + suffix
                    for part in [
                        ("首位", "首字符", "第一位"),
                        ("末位", "末字符", "最后一位"),
                    ]
                )
            else:
                form = prefix + r.choice(["将", "把"]) + "{}!" + suffix
                forms = [form.replace("!", r.choice(v)) for v in VERBS]
            if not any(f in used for f in forms):
                break
        for i, (_, answer) in enumerate(block):
            rows.append((forms[i].format(value), answer))
    return rich, {**base, "train": rows}


def math_set():
    original = build()[-1]
    train = []
    r = random.Random(302)
    for q, a in original["train"]:
        if q.startswith("列式"):
            train.append((q, a))
        else:
            formula = re.search(r"[0-9]+\+[0-9]+", q).group()
            form = r.choice(
                [
                    "请算{}。",
                    "计算{}",
                    "{}是多少？",
                    "请返回{}的和。",
                    "{}的结果是多少？",
                    "请只给出{}的结果",
                    "请计算{}等于几。",
                    "{}等于几",
                    "只算{}。",
                ]
            )
            train.append((form.format(formula), a))
    return original, {**original, "train": train}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--long", action="store_true", help="Double 4-operation training steps only"
    )
    a = p.parse_args()
    for prefix, groups, steps, width, mode, limit in (
        ("op", make(), 4800, 48, "end", 32),
        ("add", math_set(), 2400, 48, False, 40),
    ):
        if a.long:
            if prefix == "add":
                continue
            steps *= 2
        chars = sorted(set(vocab_for(groups[0])) | set(vocab_for(groups[1])))
        for seed in (73, 127, 211):
            for label, data in zip(("base", "paired"), groups):
                run(
                    a.out / f"{prefix}-{label}-s{seed}",
                    data,
                    seed,
                    steps,
                    width=width,
                    index=mode,
                    chars=chars,
                    limit=limit,
                    train_eval=len(data["train"]),
                )
