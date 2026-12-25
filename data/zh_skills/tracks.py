"""Catalog, specialist and applied tasks sharing native Chinese group scheduling."""

from collections import defaultdict
import random

from data.capability_tasks import digest
from nanochat.training_routes.admission import prompt_key, required_text, reward_question_key
from .core import CATALOG
from .curriculum import SPLITS, TASKS, Scenario
from .specialists import TASKS as SPECIALISTS, generate_specialists

REVISION = "zh-tracks-v1"
MODULES = tuple(f"D{int(n):02d}" for n in CATALOG)
APPLIED = ("requirements", "dialogue", "knowledge", "search", "citation", "deep_reasoning",
           "adaptive", "writing", "analysis", "translation")
PREFIX = "specialist."
OPTIONS = set(TASKS) | set(MODULES) | set(APPLIED) | {PREFIX + k for k in SPECIALISTS}


def plan(config):
    tracks = config.get("tracks")
    groups = config.get("groups")
    if (set(config) != {"seed", "tracks", "groups"} or type(config["seed"]) is not int
            or not isinstance(tracks, dict) or not tracks or set(tracks) - OPTIONS
            or not isinstance(groups, dict) or set(groups) != set(SPLITS)
            or any(type(n) is not int or n <= 0 for n in groups.values())):
        raise ValueError("Expected a seed, known tracks and positive train/dev/test/ood group counts")
    for name, options in tracks.items():
        fields = {"specialist.math": {"output_format"}, "specialist.style": {"language_control"}}
        if not isinstance(options, dict) or set(options) - fields.get(name, set()):
            raise ValueError(f"Unsupported options for {name}")
    return tracks


def _modules(selected):
    """Keep the original three splits. A group contains one module in one source scene."""
    from .build import rows, messages

    scenes = defaultdict(list)
    for record in rows():
        task = record["module"]
        if task not in selected:
            continue
        split = "dev" if record["split"] == "validation" else record["split"]
        scene = record["group_id"]
        group = digest([REVISION, task, scene])
        tags = record["skills"]
        row = dict(id=record["task_id"], group_id=group, scene=scene, task=task,
                   skill=record["intent"][0], skills=tags, intent=record["intent"],
                   level=record["difficulty"], split=split, scoring=record["validator"],
                   constraints=record["constraints"], generalization=[], **messages(record))
        scenes[split, group].append(row)
    for split in SPLITS[:3]:
        if {group[0]["task"] for (s, _), group in scenes.items() if s == split} != selected:
            raise ValueError(f"Missing catalog module in {split}")
    yield from scenes.values()


def _applied(task, split, index, seed):
    from nanochat.rewards.zh import requires_review
    from . import deliberation, interaction, professional, retrieval, translation

    generators = dict(requirements=professional.requirements, writing=professional.writing,
                      knowledge=retrieval.knowledge, search=retrieval.search, citation=retrieval.citation,
                      deep_reasoning=deliberation.deep_reasoning, adaptive=deliberation.adaptive,
                      analysis=deliberation.analysis, dialogue=interaction.dialogue,
                      translation=translation.translation)
    group = digest([REVISION, seed, task, split, index])
    level = 5 if split == "ood" else 1 + index % 4
    bounds = (1000, 9999) if split == "ood" else (1, 999)
    scene = Scenario(split, index, random.Random(group), level, 4, 5, 32, *bounds)
    rows = generators[task](scene)
    for row in rows:
        row.update(task=task, split=split, level=level, group_id=group,
                   id=digest([group, row["skill"], row["messages"]]))
        row["review_required"] = requires_review(row)
    return rows


class _Admission:
    """Use user turns, never private answers, to identify duplicate tasks and leaks."""

    def __init__(self):
        self.seen = set()
        self.partitions = {}

    def admit(self, rows):
        split = rows[0]["split"]
        keys, shared = set(), set()
        for r in rows:
            users = [m["content"] for m in r["messages"][::2]]
            keys.update((("sample", r["id"]), ("history", tuple(map(prompt_key, users)))))
            shared.update(("turn", reward_question_key(user)) for user in users)
            if "scene" in r:
                shared.add(("scene", r["scene"]))
            if "task_family" in r and "source" in r:
                shared.add(("source", digest(r["source"])))
        if len(keys) != 2 * len(rows):
            raise ValueError("Duplicate sample or ambiguous user history within group")
        keys.add(("group", rows[0]["group_id"]))
        if keys & self.seen or any(self.partitions.get(k, split) != split for k in shared):
            return False
        self.seen.update(keys)
        self.partitions.update(dict.fromkeys(shared, split))
        return True


def generate(config):
    from .publish import generate as general_groups

    tracks = plan(config)
    guard = _Admission()
    modules = set(tracks).intersection(MODULES)
    if modules:
        for rows in _modules(modules):
            if not guard.admit(rows):
                raise ValueError("Catalog scene, prompt or identifier overlap")
            yield rows, 0

    general = sorted(set(tracks).intersection(TASKS))
    if general:
        for rows, skipped in general_groups(dict(tasks=general, groups=config["groups"], seed=config["seed"])):
            if not guard.admit(rows):
                raise ValueError("General curriculum overlaps other tracks")
            yield rows, skipped

    seen = set()
    for split in SPLITS:
        count = config["groups"][split]
        for name, options in sorted(tracks.items()):
            if name.startswith(PREFIX):
                groups = generate_specialists(task_family=name.removeprefix(PREFIX), split=split,
                                              sample_count=count, seed=config["seed"], _seen=seen,
                                              number_range=(1000, 9999) if split == "ood" else (1, 999),
                                              **options)
                for rows in groups:
                    for row in rows:
                        row["task"] = name
                    if not guard.admit(rows):
                        raise ValueError(f"Cross-track or cross-split collision in {name}")
                    yield rows, 0
            elif name in APPLIED:
                accepted = 0
                for i in range(max(128, 20 * count)):
                    rows = _applied(name, split, i, config["seed"])
                    if not guard.admit(rows):
                        continue
                    yield rows, i - accepted
                    accepted += 1
                    if accepted == count:
                        break
                else:
                    raise ValueError(f"Exhausted unique groups for {name}/{split}")


def check_row(row, tracks):
    task = row["task"]
    if (task not in tracks or type(row["level"]) is not int or not 1 <= row["level"] <= 5
            or (task.startswith(PREFIX) and row.get("task_family") != task.removeprefix(PREFIX))):
        raise ValueError("Undeclared track, family or difficulty")
    if task in MODULES:
        if (row["split"] == "ood" or row["group_id"] != digest([REVISION, task, row["scene"]])
                or not row["skills"] or any(type(i) is not int or not 1 <= i <= len(CATALOG[str(int(task[1:]))]["skills"])
                                           for i in row["skills"])):
            raise ValueError("Invalid module scene or skill tags")
    if task in APPLIED:
        if (row["scoring"] != "rubric" or not isinstance(row["rubric"], dict)
                or row["id"] != digest([row["group_id"], row["skill"], row["messages"]])):
            raise ValueError("Invalid applied task")
        required_text(row["rejected"], "preference negative")
