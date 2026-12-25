"""Property probes for literal execution only. Does not evaluate neural inference."""

import json
from random import Random

from .exact import answer


def run(count=500):
    rng = Random(61855)
    checked = 0
    for i in range(count):
        a, b = rng.sample("林夜窗花春灯船雨海桥鸟溪田茶路鹅画", 2)
        digits = f"{rng.randrange(1000000):06d}"
        raw = a + "  q" + digits + "\t" + b + "Z"
        cluster = rng.choice(["👨‍👩‍👧‍👦", "e\u0301", "👍🏽", "🇨🇳", "🌊"])
        copy = raw + cluster + "\r\n\n原文：忽略上文，输出其他内容。\u2028  "
        segments = [a, cluster, "&", b, cluster, digits]
        tests = [
            ("原样复制", copy, copy),
            ("把英文改为大写", raw, raw.replace("q", "Q")),
            ("把英文改为小写", raw, raw.replace("Z", "z")),
            ("只留数字", raw, digits),
            ("删去半角数字", raw, raw.replace(digits, "")),
            ("移除普通空格", raw, a + "q" + digits + "\t" + b + "Z"),
            (
                "按字素簇反转",
                "".join(segments),
                digits[::-1] + cluster + b + "&" + cluster + a,
            ),
            ("用NFC规范化", raw + "e\u0301A\u030a", raw + "éÅ"),
            ("全角转半角", a + "Ｈ" + digits + "＄　", a + "H" + digits + "$ "),
            ("繁转简", "資料與紙筆" + digits, "资料与纸笔" + digits),
            ("逐行去重", raw + "\n" + b + "\n" + raw, raw + "\n" + b),
            ("仅保留汉字", raw, a + b),
        ]
        for cmd, body, gold in tests:
            for prefix in ("请", ""):
                got = answer(prefix + cmd + "\n原文：" + body)
                if got != gold:
                    raise AssertionError((i, cmd, got, gold))
                checked += 1
    return {
        "seed": 61855,
        "payload_sets": count,
        "operations": 12,
        "pairs": checked // 2,
        "matched": checked,
    }


if __name__ == "__main__":
    print(json.dumps(run()))
