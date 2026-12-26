"""Single-hop registration facts. Partition a source before producing any edits."""

import random
from string import ascii_uppercase

from data.capability_tasks import digest

from .curriculum import SPLITS, Scenario
from .prompt_io import dump

REVISION = "zh-fact-binding-v1"
TASK = "fact_binding"
SKILLS = ("original", "swapped", "irrelevant", "missing", "conflict", "false_premise", "natural")
CONTROLS = ("true_premise", "consistent", "date_control", "natural_missing")
_HEADER = "只写数字，缺记录写资料不足，矛盾写资料冲突，前提不符写前提错误。"
_FORMAT = (
    "只给JSON对象。answer写答案字符串，evidence列出所有依据的资料字母，按升序组成数组，"
    "confidence用0到1的数字表示有充分依据给出具体数字答案的把握度。"
)
_NATURAL = {
    "dev": ("帮我看下{}呗？", "查一下{}吧？"),
    "test": ("能告诉我{}吗？",),
    "ood": ("想问问{}呢？",),
}


def group(split, index, *, seed, evidence=False, controls=False):
    """Train returns a common anchor, its swap and an independent, label-matched control."""
    if (
        split not in SPLITS
        or type(seed) is not int
        or type(index) is not int
        or index < 0
        or type(evidence) is not bool
        or type(controls) is not bool
    ):
        raise ValueError("Invalid fact-binding scene")
    identity = [REVISION, split, seed, index]
    rng = random.Random(digest(identity))
    scene = Scenario(split, index, rng, 1, 3, 5, 32, 1, 9)
    # Scenario assigns disjoint surname pools. Alternate similar names, balance
    # the queried record's position, and sample its letter independently.
    who, other, control, peer = scene.names(4, similar=index % 2 == 0)
    # Keep the same character count in the independent pair.
    control, peer = control[:2] + who[2:], peer[:2] + other[2:]
    labels = rng.sample(ascii_uppercase, 3)
    order = rng.sample([1, 2], 2)
    order.insert((seed + index) % 3, 0)
    a, b, c, d = rng.sample(range(1, 10), 4)
    item, extra = rng.sample(("图书", "包裹", "海报", "展品", "样品", "画册", "报刊"), 2)
    day = rng.choice(("今天", "今日"))
    verb = rng.choice(("为", "是"))
    prefix = scene.phrasing("", "请问", "问：")
    natural = rng.choice(_NATURAL[split]) if split != "train" else None

    def render(skill, name=who, distractor=other):
        changed = skill in ("swapped", "control", "true_premise")
        n, m = (b, a) if changed else (a, b)
        missing = skill in ("missing", "natural_missing")
        first = "昨天" if missing else day
        second = "昨天" if skill == "date_control" else day
        if skill == "irrelevant":
            m = n if index % 2 == 0 else d
        tail = (distractor, "昨天", item, c) if index % 2 == 0 else (name, day, extra, c)
        duplicate = skill in ("conflict", "consistent")
        if duplicate:
            tail = (name, day, item, c if skill == "conflict" else n)
        facts = ((name, first, item, n), (distractor, second, item, m), tail)
        lines = []
        for i in order:
            person, date, attr, value = facts[i]
            lines.append(f"[{labels[i]}] {person}{date}登记的{attr}总数{verb}{value}。")
        topic = f"{name}{day}登记的{item}总数"
        query = f"{prefix}{topic}是多少？"
        if skill in ("false_premise", "true_premise"):
            query = f"既然{topic}是{b}，翻倍后是多少？"
        elif skill in ("natural", "natural_missing"):
            query = natural.format(topic)
        else:
            assert skill in SKILLS + CONTROLS or skill == "control"
        if skill not in ("natural", "natural_missing"):
            lines.insert(0, _HEADER if not evidence else _HEADER.replace("只写数字", "有记录写数字"))
        lines.append(query)
        answer = {
            "conflict": "资料冲突",
            "missing": "资料不足",
            "natural_missing": "资料不足",
            "false_premise": "前提错误",
            "true_premise": str(2 * b),
        }.get(skill, str(n))
        refs = [] if missing else sorted([labels[0], labels[2]] if duplicate else [labels[0]])
        answerable = answer.isdigit()
        if evidence:
            lines.append(_FORMAT)
            reply = dump({"answer": answer, "evidence": refs, "confidence": int(answerable)})
        else:
            reply = answer
        holdout = ["entity", "wording"] if skill in ("natural", "natural_missing") else ["entity"]
        row = scene.row(
            skill,
            "\n".join(lines),
            reply,
            "reliability" if evidence else "exact",
            holdout=holdout,
            answerable=answerable,
            evidence=refs,
        )
        doc = digest([*identity, "control" if skill == "control" else "source"])
        row.update(
            task=TASK,
            split=split,
            level=1,
            group_id=doc,
            document_id=doc,
            id=digest([doc, skill, row["messages"]]),
        )
        return row

    if split == "train":
        return [render("original"), render("swapped"), render("control", control, peer)]
    return [render(skill) for skill in (SKILLS + CONTROLS if controls else SKILLS)]
