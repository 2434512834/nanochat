"""Additional length and boundary coverage. Length four now counts as seen."""

from varied import tasks
from transfer import universe
import random
import string
from runner import encode, train


def augmented(t):
    r = tasks(t)
    rng = random.Random(45146)
    extra = []
    for s in universe("copy")[1280:3328]:
        c = rng.choice(string.ascii_lowercase)
        d = str(rng.randrange(10))
        v = rng.choice([s, s, s + d, s + c, s + d + c, s + d + c + d])
        for prompt in rng.sample(
            ["原样复制", "原样复制：", "复制", "照抄", "请原样复制", "复制："], 2
        ):
            extra.append((prompt + v, v))
    keys = {tuple(row[2]) for row in r["train"]}
    prior = len(keys)
    for item in extra:
        row = encode(t, item)
        key = tuple(row[2])
        if key not in keys:
            r["train"].append(row)
            keys.add(key)
    assert all(
        not keys.intersection(tuple(row[2]) for row in seq)
        for k, seq in r.items()
        if k != "train"
    )
    assert len(keys) > prior
    return r


if __name__ == "__main__":
    train(
        "coverage",
        task="mixed",
        arm="exact",
        source="varied",
        records=augmented,
        steps=960,
        batch=32,
        main=2e-4,
        head=2e-4,
        save=True,
    )
