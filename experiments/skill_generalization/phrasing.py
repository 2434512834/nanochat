"""A fresh wording panel and matched 4-way controls. Training set size stays fixed."""

import argparse
import random
import re
from pathlib import Path
from string import ascii_uppercase, digits

from commands import FORMS, OPS
from lab import run, vocab_for
from permute import expand

SYN = [
    ("原样返回{}。", "请你照抄{}。", "将{}复制一遍", "按原文抄写{}。", "把{}抄给我"),
    (
        "反向写出{}。",
        "请你逆序输出{}。",
        "将{}倒过来写",
        "从后往前抄写{}。",
        "把{}反过来给我",
    ),
    (
        "首位是{}的哪个字符？",
        "请你写出{}的第一位。",
        "将{}首字符给我",
        "只写{}的开头一位",
        "给我{}首位",
    ),
    (
        "末位是{}的哪个字符？",
        "请你写出{}的最后一位。",
        "将{}末字符给我",
        "只写{}的结尾一位",
        "给我{}末位",
    ),
]
HOLD = [
    ("帮我原样抄写{}。", "请复制{}给我吧", "把{}照抄给我"),
    ("帮我倒序写出{}。", "请反向输出{}给我吧", "把{}逆序发给我"),
    ("帮我写出{}的首位。", "请取{}的第一位", "把{}的首字符发给我"),
    ("帮我写出{}的末位。", "请取{}的最后一位", "把{}的末字符发给我"),
]


def arms():
    d = expand()
    r = random.Random(9702)
    altered = []
    for n, (q, a) in enumerate(d["train"]):
        value = re.search("[A-Z0-9]+", q).group()
        op = n % 4
        template = r.choice(FORMS[op][:3] + SYN[op]) if n >= 4 else FORMS[op][0]
        altered.append((template.format(value), a))
    reserved = {
        re.search("[A-Z0-9]+", q).group() for rows in d.values() for q, _ in rows
    }
    for n in range(256):
        while True:
            v = "".join(r.choices(ascii_uppercase + digits, k=r.randint(3, 16)))
            if (
                v not in reserved
                and v[0] != v[-1]
                and "ADC" not in v
                and "ABC" not in v
            ):
                break
        reserved.add(v)
        for op, answer, templates in zip(OPS, [v, v[::-1], v[0], v[-1]], HOLD):
            d.setdefault("unseen-" + op, []).append(
                (templates[n % 3].format(v), answer)
            )
    return d, {**d, "train": altered}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[73, 127, 211])
    a = p.parse_args()
    original, augmented = arms()
    chars = sorted(set(vocab_for(original)) | set(vocab_for(augmented)))
    for seed in a.seeds:
        for name, data in (("basic", original), ("richer", augmented)):
            run(
                a.out / f"{name}-s{seed}",
                data,
                seed,
                4800,
                width=48,
                index="end",
                chars=chars,
                limit=32,
                train_eval=len(data["train"]),
            )
