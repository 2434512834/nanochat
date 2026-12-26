"""Learning ladder. Within-task sizes are prefixes of one shuffled training pool."""

from collections import Counter
from functools import lru_cache
from runner import train, O, json, random
from transfer import make, tokenize


@lru_cache(maxsize=1)
def alphabet(t):
    values = []
    for i in range(8192):
        try:
            v = t.decode_single_token_bytes(i).decode()
        except (UnicodeError, KeyError, ValueError):
            continue
        if (
            len(v) == 1
            and ("一" <= v <= "龥" or v.isascii() and v.isalnum())
            and t.encode(v) == [i]
        ):
            values.append(v)
    random.Random(7712).shuffle(values)
    return values


def records(stage, n):
    def build(t):
        rng = random.Random(763)
        chars = alphabet(t)

        def values(k, count):
            if k == 1:
                return chars[:count]
            vals = {}
            while len(vals) < count:
                v = "".join(rng.choices(chars[:96], k=k))
                if len(t.encode(v)) == k:
                    vals[v] = True
            return list(vals)

        if stage in ("retell", "shorten"):
            names = [
                "小" + a + b
                for a in "明林云风雨红雪白丽华春乐星山海青月秋兰宁"
                for b in "明林云风雨红雪白丽华春乐星山海青月秋兰宁"
                if a != b
            ]
            objects = (
                "苹果 梨子 草莓 桃子 橘子 葡萄 香蕉 西瓜 橙子 芒果 书 本子".split()
            )
            questions = [(name, obj) for name in names for obj in objects]
            rng.shuffle(questions)

            def pair(r, template=False, longer=False):
                name, obj = r
                if longer:
                    obj = (
                        "一袋" + obj
                        if obj not in ["书", "本子", "西瓜"]
                        else "两件商品"
                    )
                if stage == "retell":
                    cmd = "请用“买了”复述：" if template else "用“买了”复述："
                    return (
                        cmd + name + "购买了" + obj + "。",
                        name + "买了" + obj + "。",
                    )
                cmd = "请去掉时间和地点：" if template else "去掉时间和地点："
                return (
                    cmd + "昨天" + name + "在商店买了" + obj + "。",
                    name + "买了" + obj + "。",
                )

            dev = questions[:32]
            tr = questions[32 : n + 32]
            extra = [pair(s, longer=True) for s in dev]
        else:

            def pair(v, template=False):
                cmd = "请复制：" if template else "原样复制："
                if stage == "fixed":
                    return ("请回答“好”：" if template else "只回答“好”：") + v, "好"
                return cmd + v, v

            ks = {
                "fixed": [2],
                "single": [1],
                "two": [2],
                "four": [4],
                "var": [1, 2, 3, 4],
            }[stage]
            seq = [values(k, (n + 32 + len(ks) - 1) // len(ks)) for k in ks]
            data = [w for bundle in zip(*seq) for w in bundle]
            dev = data[:32]
            tr = data[32 : 32 + n]
            if len(tr) < n:
                raise ValueError("insufficient unique single characters")
            extra = [pair(s) for s in values(max(ks) + 1, 32)]
        rows = dict(
            train=[pair(s) for s in tr],
            unseen=[pair(s) for s in dev],
            template=[pair(s, True) for s in tr[:32]],
            both=[pair(s, True) for s in dev],
            longer=extra,
        )
        lens = {
            k: dict(Counter(len(t.encode(a)) for _, a in v)) for k, v in rows.items()
        }
        (O / f"length_{stage}_{n}.json").write_text(json.dumps(lens))
        return tokenize(t, rows)

    return build


if __name__ == "__main__":
    for n, steps in [(1, 64), (8, 128), (32, 192), (128, 320), (512, 384), (2048, 480)]:
        for stage in (
            "fixed",
            "single",
            "two",
            "four",
            "var",
            "digits",
            "reverse",
            "case",
            "retell",
            "shorten",
        ):
            # The 2048-operation runs with the same dataset are in transfer.py.
            key = f"grid_{stage}_{n}"
            if (O / (key + ".json")).exists():
                continue
            if stage in ("digits", "reverse", "case") and n == 2048:
                continue
            factory = (
                make(stage, n)
                if stage in ("digits", "reverse", "case")
                else records(stage, n)
            )
            try:
                train(
                    key,
                    n,
                    arm="exact",
                    steps=steps,
                    batch=16 if n <= 128 else 32,
                    records=factory,
                    task=stage,
                )
            except ValueError as e:
                if "insufficient unique" not in str(e):
                    raise
                print("unsupported", key, e)
