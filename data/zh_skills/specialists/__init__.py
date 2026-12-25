"""Deterministic specialist groups for the native conversation and exact RLVR paths."""
from dataclasses import dataclass
import random
import re

from data.capability_tasks import digest
from nanochat.training_routes.admission import reward_question_key
from ..curriculum import Scenario, SPLITS
from ..zh_text import instruction
from . import text
from .code import code
from .grounded import evidence, style, style_metrics
from .logic import logic, solve_logic
from .math import arithmetic, VIEWS

VERSION = "zh-specialists-v1"
FRAMES = {
    "direct": "按要求完成下面的任务。\n{}",
    "question": "我有一个问题需要你处理。\n{}",
    "work_order": "请阅读这张任务单并给出所要求的内容。\n{}",
    "exercise": "请依照题中约定作答。\n{}",
}
GENERATORS = {
    "copy": text.copy_text, "edit": text.edit, "format": text.convert, "extract": text.extract,
    "grammar": text.grammar, "instruction": instruction, "constraints": text.constraints,
    "compose": text.compose, "math": arithmetic, "logic": logic, "evidence": evidence,
    "style": style, "code": code,
}
TASKS = tuple(GENERATORS)
__all__ = ["generate_specialists", "solve_logic", "style_metrics", "TASKS"]


@dataclass(frozen=True, kw_only=True)
class SpecialistScene(Scenario):
    entity_pool: tuple
    focus: str | None = None

    def variant(self, choices):
        if self.focus is None:
            return super().variant(choices)
        if self.focus not in choices:
            raise ValueError(f"Unknown specialist skill {self.focus!r} for {tuple(choices)}")
        return self.focus

    def names(self, count, *, similar=False):
        if not self.entity_pool:
            return super().names(count, similar=similar)
        if len(self.entity_pool) < count:
            raise ValueError(f"Not enough distinct entities for this task, need {count}")
        return self.rng.sample(self.entity_pool, count)


def _range(value, lo, hi, distinct=False):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(x) is not int for x in value)
            or not lo <= value[0] <= value[1] <= hi or (distinct and value[0] == value[1])):
        raise ValueError(f"Invalid inclusive range {value} for [{lo}, {hi}]")
    return tuple(value)


def generate_specialists(*, seed, sample_count, task_family, split, difficulty=None,
                         template_family=None, entity_pool=None, length_range=(5, 32),
                         number_range=(1, 999), language="zh", output_format="native",
                         language_control=None, _seen=None, focus=None):
    """Yield sample_count complete groups. No partial group is admitted on a collision."""
    if (type(seed) is not int or type(sample_count) is not int or sample_count < 1
            or task_family not in TASKS or split not in SPLITS or language not in ("zh", "zh-CN")):
        raise ValueError("Expected a known task family, split, Chinese language and positive group count")
    if difficulty is not None and (type(difficulty) is not int or difficulty not in range(1, 6)):
        raise ValueError("Expected difficulty null or 1..5")
    if template_family is None:
        template_family = tuple(FRAMES)[SPLITS.index(split)]
    if template_family not in FRAMES:
        raise ValueError("Unknown template family")
    if entity_pool is None:
        entity_pool = []
    if (not isinstance(entity_pool, (list, tuple))
            or any(not isinstance(x, str) or not re.fullmatch(r"[\u4e00-\u9fff]{2,6}", x) for x in entity_pool)
            or len(set(entity_pool)) != len(entity_pool)):
        raise ValueError("Expected distinct Chinese entity names")
    if language_control is not None and (task_family != "style" or not isinstance(language_control, dict)):
        raise ValueError("Only style accepts language_control")
    if focus is not None:
        if (not isinstance(focus, str) or not focus or task_family in ("style", "code", "evidence")
                or (task_family == "instruction" and focus != "instruction")):
            raise ValueError("Expected a named math, logic or text skill")
    if task_family == "math":
        if output_format == "native":
            output_format = "direct"
        if isinstance(output_format, tuple):
            if (not output_format or any(v not in VIEWS for v in output_format)
                    or len(output_format) != len(set(output_format))):
                raise ValueError("Expected distinct math views")
        elif output_format not in (*VIEWS, "mixed"):
            raise ValueError("Expected direct, steps, json, tool or mixed")
    elif output_format != "native":
        raise ValueError("Non-math tasks require native output format")
    bounds = _range(length_range, 4, 4096)
    numbers = _range(number_range, 1, 10**9, distinct=True)
    if _seen is None:
        _seen = set()
    accepted = 0
    for i in range(max(128, 20 * sample_count)):
        level = difficulty or (5 if split == "ood" else i % 4 + 1)
        # Deliberately share underlying math instances between the direct/steps/JSON views.
        key = [VERSION, seed, task_family, split, i, level, bounds, numbers, entity_pool]
        if focus is not None:
            key.append(focus)
        c = SpecialistScene(split, i, random.Random(digest(key)), level, 4, *bounds, *numbers,
                            entity_pool=tuple(entity_pool), focus=focus)
        options = {}
        if task_family == "math":
            options = {"output_format": output_format}
        elif task_family == "logic" and focus is not None:
            options = {"contrast": True}
        elif task_family == "style":
            options = language_control or {}
        rows = GENERATORS[task_family](c, **options)
        group = digest([*key, [r["messages"][0]["content"] for r in rows]])
        questions, identities = set(), set()
        for row in rows:
            message = row["messages"][0]
            # Keep the first-turn control prefix at offset zero.
            prompt = message["content"]
            if task_family == "style":
                header, body = prompt.split("，", 1)
                message["content"] = header + "，" + FRAMES[template_family].format(body)
            else:
                message["content"] = FRAMES[template_family].format(prompt)
            questions.add(reward_question_key(message["content"]))
            identities.add(reward_question_key(row["question"] if task_family == "math" else prompt))
            if focus is not None:
                row.update(focus=focus, candidate_index=i)
                # Keep the same raw text out of differently phrased tasks and splits.
                if "source" in row:
                    identities.add(("source", digest(row["source"])))
            row.update(id=digest([group, row["messages"]]), group_id=group, task=task_family,
                       task_family=task_family, level=level, difficulty=level, split=split,
                       template_family=template_family, language=language)
            row.setdefault("output_format", "native")
            if split != "train" and "template" not in row["generalization"]:
                row["generalization"].append("template")
        if len(questions) != len(rows):
            raise ValueError("Conflicting prompts within one specialist group")
        if (questions | identities) & _seen:
            continue
        _seen.update(questions | identities)
        yield rows
        accepted += 1
        if accepted == sample_count:
            return
    raise ValueError(f"Insufficient unique groups for {split}/{task_family}: {accepted}/{sample_count}")
