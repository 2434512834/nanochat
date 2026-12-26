"""Frozen content split. No inference rule or execution engine."""

from random import Random
from string import ascii_uppercase as LETTERS

FORMS = (
    "复制{}给我",
    "把{}复制给我",
    "请原样抄写{}。",
    "请把{}照原样发给我",
    "返回{}原文",
    "照抄{}。",
    "将{}完整复制出来",
    "原样输出{}。",
)
REWRITE = ("请帮我复制{}给我", "请把{}原样返回。", "麻烦照抄{}给我", "把{}逐字发回来")
TYPO = ("复制{}给的我", "复制{}给我吧", "帮我复製{}给我", "复印{}给我")
EXAMPLES = [
    ("复制ABC给我", "ABC"),
    ("复制ADC给我", "ADC"),
    ("复制ADC给的我", "ADC"),
    ("麻烦把ADC原样发给我", "ADC"),
    ("复制ABC123456给我", "ABC123456"),
    ("复制ABABCABC给我", "ABABCABC"),
    ("复制AAC给我", "AAC"),
]


def build(n=1536, style="mixed", variant=0):
    if style not in {"mixed", "single"} or not 1 <= n <= 8192:
        raise ValueError((n, style))
    used = {a for _, a in EXAMPLES}

    def sample(rng, length, alphabet=LETTERS):
        for _ in range(10000):
            value = "".join(rng.choices(alphabet, k=length))
            if value not in used and "ADC" not in value and "ABC" not in value:
                used.add(value)
                return value
        raise RuntimeError("insufficient distinct inputs")

    # Same held-out payloads for all arms. Reserve discovery and confirmation panels.
    panels = []
    for seed in (119, 2281):
        r = Random(seed)
        groups = {}
        for split, lengths, forms, alphabet in (
            ("dev", range(3, 10), FORMS, LETTERS),
            ("same", range(3, 10), FORMS, LETTERS),
            ("rewrite", range(3, 10), REWRITE, LETTERS),
            ("typo", range(3, 10), TYPO, LETTERS),
            ("short3", [3], FORMS[:1], LETTERS),
            ("repeat", range(5, 10), FORMS, "ABCD"),
            ("long", range(10, 17), FORMS, LETTERS),
            ("digits", range(4, 10), FORMS, "0123456789"),
        ):
            rows = []
            for i in range(128):
                value = sample(r, r.choice(lengths), alphabet)
                rows.append((forms[i % len(forms)].format(value), value))
            groups[split] = rows
        panels.append(groups)
    rng = Random(173)
    train = [EXAMPLES[0]]
    for i in range(1, n):
        value = sample(rng, rng.randint(3, 9))
        train.append(
            (FORMS[i % len(FORMS) if style == "mixed" else 0].format(value), value)
        )
    return {"train": train, **panels[variant], "examples": EXAMPLES}
