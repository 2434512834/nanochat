"""Continue from mixed. New templates and content lengths. Preserve all previous held-out sets."""

import string
import random
from runner import train
from transfer import labels, render, universe, tokenize, examples

prompts = {
    "copy": ["原样复制：", "复制：", "请原样复制：", "照抄：", "复制下面的内容："],
    "reverse": [
        "按字符倒序：",
        "反转：",
        "请反转下面的字符：",
        "倒序：",
        "按字符反转：",
    ],
    "case": [
        "字母转大写：",
        "转大写：",
        "请改成大写：",
        "转成大写：",
        "字母改成大写：",
    ],
    "digits": [
        "只提取数字：",
        "提取数字：",
        "请提取其中的数字：",
        "只写其中的数字：",
        "提取所有数字：",
    ],
}


def tasks(t):
    rng = random.Random(7258)
    groups = {"train": []}
    for task in labels:
        vals = universe(task)
        pool = vals[256:1280]
        for i, s in enumerate(pool):
            if task != "digits":
                length = rng.choice([2, 3, 3, 3, 5, 6, 7])
                s = (
                    s
                    + str(i % 10)
                    + rng.choice(string.ascii_lowercase)
                    + str((i // 10) % 10)
                    + rng.choice(string.ascii_lowercase)
                )[:length]
            elif i % 3 == 1:
                s += str(rng.randrange(10)) + "件"
            q, a = render(task, s)
            for label in rng.sample(prompts[task], 2):
                groups["train"].append((label + s, a))
        groups[task + "_baseline"] = [render(task, s) for s in vals[:256]]
        groups[task + "_combined"] = [render(task, s, 1) for s in vals[:256]]
        groups[task + "_legacy"] = examples(task, 12, True)
        if task != "digits":
            groups[task + "_length4"] = [
                render(task, s + str(ord(s[-1]) % 10)) for s in vals[:256]
            ]
            groups[task + "_length8"] = [
                render(task, s + "1" + s + "2") for s in vals[:256]
            ]
        if task == "copy":
            groups["one_more"] = [
                ("原样复制：" + a + a[0], a + a[0]) for _, a in examples(task, 16)
            ]
            groups["no_colon"] = [("请复制" + s, s) for s in vals[:256]]
            groups["one_less_char"] = [("复制：" + s, s) for s in vals[:256]]
            groups["new_verb"] = [("请照抄：" + s, s) for s in vals[:256]]
    groups["train"] = list(dict.fromkeys(groups["train"]))
    return tokenize(t, groups)


if __name__ == "__main__":
    train(
        "varied",
        task="mixed",
        arm="exact",
        source="mixed",
        records=tasks,
        steps=1080,
        batch=32,
        main=2e-4,
        head=2e-4,
        save=True,
    )
