"""Change the instruction while holding content fixed; score all four responses together."""

import argparse
import random
from pathlib import Path
from string import ascii_uppercase, digits

from copy_cases import EXAMPLES
from lab import run, vocab_for

FORMS = [
    ("复制{}给我", "请把{}原样发给我", "将{}照抄一遍", "照抄{}给我", "复制{}给的我"),
    (
        "倒序输出{}给我",
        "请把{}倒过来发给我",
        "将{}反向输出",
        "倒过来输出{}给我",
        "倒序输出{}给的我",
    ),
    (
        "取{}的首字符",
        "请把{}的第一位发给我",
        "将{}首位写出",
        "只取{}的第一位",
        "取{}的首字苻",
    ),
    (
        "取{}的末字符",
        "请把{}的最后一位发给我",
        "将{}末位写出",
        "只取{}的最后一位",
        "取{}的末字苻",
    ),
]
OPS = ["copy", "reverse", "first", "last"]


def make(n, wide=False):
    seen = {v for _, v in EXAMPLES}
    groups = {"train": []}
    for key, count, seed in (
        ("dev", 64, 50),
        ("normal", 128, 51),
        ("long", 128, 52),
        ("beyond", 128, 53),
        ("train", n, 54),
    ):
        rng = random.Random(seed)
        wording = random.Random(seed + 901)
        for i in range(count):
            lo, hi = {"long": (10, 16), "beyond": (17, 24)}.get(
                key, (3, 16 if wide and key == "train" else 9)
            )
            while True:
                v = "".join(
                    rng.choices(ascii_uppercase + digits, k=rng.randint(lo, hi))
                )
                if (
                    v not in seen
                    and "ADC" not in v
                    and "ABC" not in v
                    and v[0] != v[-1]
                ):
                    break
            if key == "train" and i == 0:
                v = "ABC"
            seen.add(v)
            for op, answer, templates in zip(OPS, [v, v[::-1], v[0], v[-1]], FORMS):
                if key == "train":
                    template = templates[0 if i == 0 else wording.randrange(3)]
                    groups["train"].append((template.format(v), answer))
                else:
                    groups.setdefault(key + "-" + op, []).append(
                        (templates[i % 3].format(v), answer)
                    )
                    if key == "normal":
                        groups.setdefault("rewrite-" + op, []).append(
                            (templates[3].format(v), answer)
                        )
    groups["examples"] = [
        (t[j].format("ADC"), a)
        for t, a in zip(FORMS, ["ADC", "CDA", "A", "C"])
        for j in [0, 3, 4]
    ]
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[73, 127, 211])
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--steps", type=int, default=2400)
    a = p.parse_args()
    arms = [make(a.size, wide) for wide in (False, True)]
    chars = sorted(set(vocab_for(arms[0])) | set(vocab_for(arms[1])))
    for seed in a.seeds:
        for label, mode, data in (
            ("plain", False, arms[0]),
            ("end", "end", arms[0]),
            ("wide", "end", arms[1]),
        ):
            run(
                a.out / f"{label}-s{seed}",
                data,
                seed,
                a.steps,
                width=48,
                index=mode,
                chars=chars,
                limit=32,
                train_eval=len(data["train"]),
            )
