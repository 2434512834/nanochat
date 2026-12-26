"""Fixed splits generated before optimization, one held-out alphabet-product subset."""

import random
import string
from runner import train, encode, examples

labels = {
    "copy": ("原样复制：", "请复制："),
    "digits": ("只提取数字：", "提取其中的数字："),
    "case": ("字母转大写：", "改成大写："),
    "reverse": ("按字符倒序：", "请反转："),
}


def render(task, s, alt=0):
    answer = {
        "copy": s,
        "digits": "".join(c for c in s if c.isdigit()),
        "case": s.upper(),
        "reverse": s[::-1],
    }[task]
    return labels[task][alt] + s, answer


def universe(task):
    rng = random.Random(7493)
    vals = [
        a + str(i) + b
        for i in range(10)
        for a in string.ascii_lowercase
        for b in string.ascii_lowercase
    ]
    if task == "digits":
        vals = [s + "号" + str(j) + "箱" for s in vals for j in range(10)]
    rng.shuffle(vals)
    banned = {
        q.split("：")[-1]
        for rows in [examples(task, 128), examples(task, 12, True)]
        for q, a in rows
    }
    return [s for s in vals if s not in banned]


def make(task, n=2048, variable=False):
    values = universe(task)
    dev = values[:256]
    tr = values[256 : 256 + n]

    def extend(s):
        if task == "digits":
            return s + "3盒"
        return s + str(ord(s[-1]) % 10)

    def data(t):
        trset = tr
        if variable:
            trset = [
                (s[:1], s[:2], s, extend(s), extend(s) + s[:1])[i % 5]
                for i, s in enumerate(tr)
            ]
            trset = list(dict.fromkeys(trset))
        groups = dict(
            train=[render(task, s) for s in trset],
            unseen=[render(task, s) for s in dev],
            template=[render(task, s, 1) for s in trset[:128]],
            both=[render(task, s, 1) for s in dev],
            longer=[render(task, extend(s) if not variable else s + s) for s in dev],
            original=examples(task, 128),
            legacy=examples(task, 12, True),
        )
        return tokenize(t, groups)

    return data


def tokenize(t, groups):
    r = {k: [encode(t, p) for p in v] for k, v in groups.items()}
    seen = {tuple(x[2]) for x in r["train"]}
    assert len(seen) == len(r["train"])
    assert all(
        not seen.intersection(tuple(x[2]) for x in v)
        for k, v in r.items()
        if k != "train"
    )
    return r


def mixed(t):
    groups = {"train": []}
    for task in labels:
        v = universe(task)
        groups["train"] += [render(task, s) for s in v[256:1280]]
        for key, values in [
            ("unseen", [render(task, s) for s in v[:256]]),
            ("both", [render(task, s, 1) for s in v[:256]]),
            ("legacy", examples(task, 12, True)),
        ]:
            groups[task + "_" + key] = values
    return tokenize(t, groups)


if __name__ == "__main__":
    train("exact128", arm="exact", save=True)
    for task in labels:
        train(
            "wide_" + task,
            task=task,
            arm="exact",
            records=make(task),
            steps=640,
            batch=32,
            save=True,
        )
    train(
        "wide_copy461", arm="exact", records=make("copy"), steps=640, batch=32, seed=461
    )
    train("wide_control", arm="original", records=make("copy"), steps=640, batch=32)
    train(
        "mixed",
        task="mixed",
        arm="exact",
        records=mixed,
        steps=1200,
        batch=32,
        save=True,
    )
    train(
        "course",
        arm="exact",
        records=make("copy", variable=True),
        source="wide_copy",
        steps=560,
        batch=32,
        save=True,
    )
