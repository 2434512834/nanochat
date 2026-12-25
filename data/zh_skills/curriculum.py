"""Seeded groups for the native chat curriculum.

Rows here are *private*. Only the messages field belongs in SFT. For inference
also strip the reference replies, including tool observations in self-play.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lcm
import random

from data.capability_tasks import digest
from . import zh_dialogue, zh_reason, zh_text
from .core import dialogue


VERSION = "zh-curriculum-v1"
SPLITS = ("train", "dev", "test", "ood")
_GENERATORS = {
    "text": zh_text.text,
    "instruction": zh_text.instruction,
    "binding": zh_dialogue.binding,
    "style": zh_text.style,
    "concept": zh_reason.concept,
    "memory": zh_dialogue.memory,
    "reasoning": zh_reason.reasoning,
    "reliability": zh_reason.reliability,
    "language": zh_text.language,
    "tool": zh_dialogue.tool,
    "code": zh_dialogue.code,
}
TASKS = tuple(_GENERATORS)


@dataclass(frozen=True)
class Scenario:
    split: str
    index: int
    rng: random.Random
    level: int
    templates: int
    min_length: int
    max_length: int
    min_value: int
    max_value: int

    @property
    def partition(self):
        return SPLITS.index(self.split)

    def names(self, count, *, similar=False):
        """Use distinct surname pools, with near matches within a scene."""
        pool = ("林周许唐沈江彭付吴陶", "陆蒋韩陈顾宋", "罗叶秦何苏谢", "廖郝严荆邹康")[self.partition]
        family = self.rng.choice(pool)
        stems = self.rng.sample("宁阳安青澄星宇晨晓嘉欣妍乐新禾雪岚文蓉雨轩羽", count)
        return [
            (family if similar else self.rng.choice(pool)) + stem + self.rng.choice(("", "一", "然", "平", "宁"))
            for stem in stems
        ]

    def site(self):
        landmark = self.rng.choice(("松溪", "竹林", "白塔", "南湖", "海滨", "西山", "东港", "新城"))
        return landmark + self.rng.choice(("剧场", "书屋", "展厅", "礼堂", "画廊", "公园"))

    def values(self):
        return self.rng.sample(range(self.min_value, self.max_value + 1), 2)

    def phrasing(self, *choices):
        return self.rng.choice(choices[:self.templates])

    def variant(self, choices):
        """Rotate even-sized task banks against the 4-level course schedule."""
        size = len(choices)
        rotation = self.index // lcm(4, size) if size % 2 == 0 else 0
        return choices[(self.index + rotation) % size]

    def row(self, skill, question, answer, scoring="exact", *, history=(), holdout=(), **private):
        parts = [*history, question, answer]
        if len(parts) % 2 or not all(isinstance(s, str) and s.strip() for s in parts):
            raise ValueError(f"Invalid dialogue for {skill}")
        return dict(skill=skill, scoring=scoring, messages=dialogue(parts),
                    generalization=list(holdout) if self.split != "train" else [], **private)


def generate_group(task, split, index, seed=42, *, min_length=5, max_length=32,
                   min_value=1, max_value=999, templates=4, level=None):
    """Return one whole contrast group, independent of other tasks and their sizes."""
    if task not in TASKS or split not in SPLITS:
        raise ValueError("Unknown curriculum task or split")
    numbers = (seed, index, min_length, max_length, min_value, max_value, templates)
    if any(type(x) is not int for x in numbers) or index < 0:
        raise ValueError("Expected integer options and a nonnegative index")
    if not 4 <= min_length <= max_length <= 4096 or not 1 <= min_value < max_value <= 10**9:
        raise ValueError("Expected 4..4096 characters and two or more values in 1..10**9")
    if level is None:
        level = 5 if split == "ood" else 1 + index % 4
    if type(level) is not int or not 1 <= level <= 5 or not 1 <= templates <= 4:
        raise ValueError("Expected level 1..5 and templates 1..4")
    identity = [VERSION, task, split, index, seed, level]
    rng = random.Random(digest(identity))
    context = Scenario(split, index, rng, level, templates, min_length, max_length,
                       min_value, max_value)
    rows = _GENERATORS[task](context)
    group_id = digest([*identity, templates, min_length, max_length, min_value, max_value])
    for row in rows:
        row.update(task=task, split=split, level=level, group_id=group_id,
                   id=digest([group_id, row["skill"], row["messages"]]))
    return rows
