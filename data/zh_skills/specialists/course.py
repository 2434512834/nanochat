"""Focused lessons using the native Chinese grouped epoch and specialist generators."""

from data.capability_tasks import digest
from ..curriculum import SPLITS
from . import _range, generate_specialists
from .logic import SKILLS as LOGIC
from .math import SKILLS as MATH, TOOL_SKILLS, VIEWS


REVISION = "zh-specialist-course-v1"
SUBJECTS = ("math", "logic", "text_ops")
TEXT_FAMILIES = ("copy", "edit", "extract", "format", "constraints", "compose")


def _selection(subject, name):
    if subject == "text_ops":
        if name == "instruction":
            return name, name
        family, _, skill = name.partition(".")
        if family in TEXT_FAMILIES and skill:
            # SpecialistScene.variant checks against the generator's actual bank.
            return family, skill
    elif name in (MATH if subject == "math" else LOGIC):
        return subject, name
    raise ValueError(f"Unknown {subject} selection {name!r}")


def _ranges(spec):
    return dict(length_range=_range(spec["length_range"], 4, 4096),
                number_range=_range(spec["number_range"], 1, 10**9, distinct=True))


def _names(values):
    return (isinstance(values, list) and bool(values)
            and all(isinstance(v, str) and v for v in values) and len(set(values)) == len(values))


def plan(config):
    """One independent RNG stream per (lesson, subject, skill) and split."""
    keys = {"specialist_course", "seed", "groups_per_skill", "lessons", "ood"}
    if set(config) != keys or config["specialist_course"] != REVISION or type(config["seed"]) is not int:
        raise ValueError("Expected a versioned Chinese specialist course and an integer seed")
    counts = config["groups_per_skill"]
    if (not isinstance(counts, dict) or set(counts) != set(SPLITS)
            or any(type(v) is not int or v < 1 for v in counts.values())):
        raise ValueError("Expected positive groups_per_skill for train/dev/test/ood")
    required = {"number_range", "length_range"}
    ood = config["ood"]
    if not isinstance(ood, dict) or set(ood) != required:
        raise ValueError("Expected explicit OOD number and length ranges")
    held = _ranges(ood)
    lessons = config["lessons"]
    if not isinstance(lessons, list) or not lessons:
        raise ValueError("Expected at least one specialist lesson")
    order, previous = {}, 0
    for lesson in lessons:
        if (not isinstance(lesson, dict) or not required <= lesson.keys()
                or set(lesson) - required - {"level", "train_math_views", *SUBJECTS}
                or not set(lesson).intersection(SUBJECTS)):
            raise ValueError("Invalid specialist lesson")
        level = lesson.get("level")
        if type(level) is not int or not previous < level < 5:
            raise ValueError("Use strictly increasing lesson levels 1..4, reserving level 5 for OOD")
        previous = level
        ranges = _ranges(lesson)
        if any(ranges[k][1] >= held[k][0] for k in required):
            raise ValueError("OOD ranges must start above all lesson ranges")
        views = lesson.get("train_math_views", ["direct"])
        if (not _names(views) or set(views) - set(VIEWS)
                or ("train_math_views" in lesson and "math" not in lesson)):
            raise ValueError("Expected distinct train_math_views for a math lesson")
        for subject in SUBJECTS:
            if subject not in lesson:
                continue
            names = lesson[subject]
            if not _names(names):
                raise ValueError(f"Expected distinct {subject} skills")
            for name in names:
                family, focus = _selection(subject, name)
                options = dict(ranges, task_family=family, focus=focus)
                if subject == "math":
                    if "tool" in views and focus not in TOOL_SKILLS:
                        raise ValueError(f"No exact calculator view for {focus}")
                    options["output_format"] = tuple(views)
                order[level, subject, name] = options
    return order


def generate(config):
    schedule = plan(config)
    seen = set()
    for split in SPLITS:
        count = config["groups_per_skill"][split]
        skipped = dict.fromkeys(SUBJECTS, 0)
        for (level, subject, name), spec in schedule.items():
            options = spec.copy()
            if split == "ood":
                options.update(config["ood"])
            if subject == "math" and split != "train":
                # Held-out references must be plain text, without a prefilled tool result.
                options["output_format"] = "direct"
            groups = generate_specialists(seed=config["seed"], sample_count=count, split=split,
                                           difficulty=5 if split == "ood" else level, _seen=seen, **options)
            previous = -1
            for rows in groups:
                for row in rows:
                    row.update(task=subject, lesson=level, selection=name)
                    if subject == "text_ops":
                        row["skill"] = f'{row["task_family"]}.{row["skill"]}'
                current = rows[0]["candidate_index"]
                skipped[subject] += current - previous - 1
                previous = current
                yield rows, skipped[subject]


def check_row(row, schedule, split):
    """Admit only declared specialist families, levels and answer views for native SFT."""
    level, subject, selection = row["lesson"], row["task"], row["selection"]
    if type(level) is not int or (level, subject, selection) not in schedule:
        raise ValueError("Unexpected specialist lesson or selection")
    options = schedule[level, subject, selection]
    views = options.get("output_format", ("native",))
    if split == "dev" and subject == "math":
        views = ("direct",)
    if subject != "text_ops":
        skills = {selection}
    elif selection == "instruction":
        skills = {f"instruction.{k}" for k in
                  ("copy", "reverse", "digits", "letters", "rephrase", "order_a", "order_b")}
    elif options["task_family"] == "extract":
        skills = {f'extract.{kind}_{options["focus"]}' for kind in ("json", "table", "text")}
    else:
        skills = {selection}
    if (type(row["level"]) is not int or row["level"] != level
            or row["task_family"] != options["task_family"] or row["focus"] != options["focus"]
            or row["skill"] not in skills or row["output_format"] not in views
            or row["id"] != digest([row["group_id"], row["messages"]])):
        raise ValueError("Specialist row violates the declared lesson")
