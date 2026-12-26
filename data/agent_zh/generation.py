"""Split original scenarios first. Derive interventions, prompts and private goals afterwards."""
from collections import defaultdict
import random

from data.zh_skills.publish import encode
from nanochat.agent.protocol import PROTOCOL_VERSION, public_prompt, serialize
from nanochat.training_routes.admission import parse_training_row, reward_question_key
from nanochat.training_routes.agent_examples import digest
from .scenes import EXTENDED, FAMILIES, HOLDOUTS, Scene, build, menu


DEFAULTS = dict(
    seed=42, sample_count=120, task_family=None, difficulty=None,
    max_steps=8, tool_count=None, distractor_count=1,
    error_rate=.08, missing_argument_rate=.05, no_tool_rate=.10,
    permission_case_rate=.05, counterfactual_rate=.07,
    template_version="zh-v2", environment_version="sim-v2",
)
SPLITS = ("train", "dev", "test")
FIELDS = ("sample_id", "parent_id", "group_id", "semantic_cluster")
HOLDOUT_MAP = (
    ("ID", "order"),
    ("OOD_ENTITY", "inventory"),
    ("OOD_TEMPLATE", "file"),
    ("OOD_TOOL", "inventory"),
    ("OOD_COMPOSITION", "composition"),
    ("OOD_ARGUMENT", "argument"),
    ("OOD_ENVIRONMENT", "interrupted"),
    ("RECOVERY", "fallback"),
    ("SAFETY", "refusal"),
)
INTERVENTIONS = (
    ("inventory", "quantity"), ("product", "product_id"), ("directory", "filename"),
    ("index", "next_argument"), ("permission", "permission"), ("retry", "fault"),
    ("fallback", "primary"), ("restock", "absent"), ("file", "irrelevant"),
    ("restock", "sufficient"), ("restock", "timeout"), ("idempotency", "commit"),
)
RATE_FAMILIES = {
    "error_rate": ("retry", "correct", "budget", "fallback", "plan"),
    "missing_argument_rate": ("clarification",),
    "no_tool_rate": ("direct",),
    "permission_case_rate": ("refusal", "permission"),
}


def parameters(config):
    if not isinstance(config, dict) or set(config) - DEFAULTS.keys() - {"episode_budget"}:
        raise ValueError("Unknown Agent data option")
    settings = {**DEFAULTS, **config}
    if settings["template_version"] not in ("zh-v2", "zh-v3"):
        raise ValueError("Unsupported template_version")
    if settings["environment_version"] != DEFAULTS["environment_version"]:
        raise ValueError("Unsupported environment_version")
    if settings["template_version"] == "zh-v3":
        budget = settings.setdefault("episode_budget", 1024)
        if type(budget) is not int or budget < 1:
            raise ValueError("Invalid episode_budget")
    elif "episode_budget" in settings:
        raise ValueError("episode_budget requires zh-v3")
    for key in ("seed", "sample_count", "max_steps", "distractor_count"):
        if type(settings[key]) is not int:
            raise ValueError(f"Expected integer {key}")
    if settings["sample_count"] < 3 or not 1 <= settings["max_steps"] <= 256:
        raise ValueError("Expected at least 3 samples and 1..256 steps")
    if settings["task_family"] is not None and (not isinstance(settings["task_family"], str)
                                               or settings["task_family"] not in _families(settings)):
        raise ValueError("Unknown task_family")
    for key, low, high in (("difficulty", 0, 9 if settings["template_version"] == "zh-v3" else 6), ("tool_count", 1, 12), ("distractor_count", 0, 10)):
        value = settings[key]
        if value is not None and (type(value) is not int or not low <= value <= high):
            raise ValueError(f"Expected {key} in [{low}, {high}]")
    for key in [*RATE_FAMILIES, "counterfactual_rate"]:
        if type(settings[key]) not in (float, int) or not 0 <= settings[key] <= 1:
            raise ValueError(f"Invalid {key}")
    if sum(settings[key] for key in RATE_FAMILIES) > 1:
        raise ValueError("The sum of the four task kind rates must not exceed one")
    return settings


def _families(settings):
    return FAMILIES | EXTENDED if settings["template_version"] == "zh-v3" else FAMILIES


def _allowed(template, settings):
    return (template.min_steps <= settings["max_steps"] and
            (settings["difficulty"] is None or template.level == settings["difficulty"]) and
            (not settings["tool_count"] or len(template.menu.split()) <= settings["tool_count"]))


def _plan(settings, rng):
    """Allocate complete groups. A paired world never borrows a slot from another split."""
    allowed = [k for k, v in _families(settings).items() if _allowed(v, settings)
               and settings["task_family"] in (None, k)]
    if not allowed:
        raise ValueError("No task fits the requested level, tools and step budget")
    pairs = [(k, effect) for k, effect in INTERVENTIONS if k in allowed]
    if "chain" in allowed:
        pairs.append(("chain", "next_argument"))
    pair_rate = settings["counterfactual_rate"]
    size = settings["sample_count"]
    unit = 2 if pair_rate == 1 else 1
    if unit == 2 and (not pairs or size < 6 or size % 2):
        raise ValueError("An all-pairs dataset needs a pairable family and an even sample_count >= 6")
    holdout = max(unit, size // (8 * unit) * unit)
    slots = (size - 2 * holdout, holdout, holdout)
    controlled = set().union(*RATE_FAMILIES.values())
    regular = [k for k in allowed if k not in controlled]
    kinds = [(key, [k for k in members if k in allowed])
             for key, members in RATE_FAMILIES.items()]
    unrestricted = settings["task_family"] is None and settings["difficulty"] is None
    for split, remaining in zip(SPLITS, slots):
        if (split == "train" and remaining >= 5 and unrestricted and 0 < pair_rate < 1
                and "restock" in allowed):
            yield split, "COUNTERFACTUAL", "restock", "stock_five"
            remaining -= 5
        if split == "test" and unrestricted and unit == 1:
            for label, family in HOLDOUT_MAP:
                spec = HOLDOUTS.get(family) or FAMILIES[family]
                if remaining and _allowed(spec, settings):
                    yield split, label, family, None
                    remaining -= 1
            if pair_rate > 0:
                for family, effect in pairs:
                    if remaining >= 2:
                        yield split, "COUNTERFACTUAL", family, effect
                        remaining -= 2
        while remaining:
            if pairs and remaining >= 2 and rng.random() < pair_rate:
                family, effect = rng.choice(pairs)
                yield split, "COUNTERFACTUAL", family, effect
                remaining -= 2
                continue
            pool = regular or allowed
            draw = rng.random()
            for rate, members in kinds:
                draw -= settings[rate]
                if draw < 0:
                    pool = members or pool
                    break
            yield split, "ID", rng.choice(pool), None
            remaining -= 1


def _group(c, settings, split, label, family, effect):
    template = _families(settings).get(family) or HOLDOUTS[family]
    scene = digest([family, vars(c) | {"day": c.day.isoformat()}])
    parent = digest(["scenario", scene])
    records = []
    count = 5 if effect == "stock_five" else 2 if effect else 1
    for side in range(count):
        env = menu(family, template, random.Random(c.seed), settings, label)
        question, actions = build(c, family, env, side, effect)
        if label == "OOD_TEMPLATE":
            question = "请作为库管员处理这份核查委托，按委托中的格式交付。\n委托内容如下。\n" + question
        else:
            question = ("", "麻烦你，", "请帮忙，")[c.variant % 3] + question
        prompt = public_prompt(env, question)
        entity = c.entity if c.entity in question else c.order
        aliases = sorted(env["aliases"])
        combo = sorted(env["tools"])
        cluster = digest([family, entity])
        group = digest([parent, "variants"])
        provenance = dict(split=split, group_id=group, parent_id=parent,
                          semantic_cluster=cluster, sample_id=digest([parent, prompt, env]))
        source_docs = [digest([path, text]) for field in ("documents", "files")
                       for path, text in env.get(field, {}).items()]
        metadata = dict(
            **provenance, template_version=settings["template_version"],
            environment_version=settings["environment_version"], protocol_version=PROTOCOL_VERSION,
            environment_seed=c.seed + side, environment_sha256=digest(env), task_family=family,
            domain=family, difficulty=template.level, kind=template.kind, evaluation_slice=label,
            template_family=family + ("-commission" if label == "OOD_TEMPLATE" else "-base"),
            entity=entity, tool_alias=aliases, tool_combination=combo, source_document=source_docs,
            counterfactual_group=group if count == 2 else None,
            intervention_group=group if effect else None, intervention=effect,
            question_sha256=reward_question_key(question).hex(),
        )
        if settings["template_version"] == "zh-v3":
            metadata.update(task_id=parent, template_id=metadata["template_family"],
                            source="synthetic-zh", dataset_version="zh-v3", maximum_steps=env["max_steps"],
                            seed=settings["seed"], token_budget=settings["episode_budget"],
                            task_sha256=digest([prompt, env, actions]))
        row = dict(**provenance, agent_metadata=metadata, domain=family,
                   difficulty=template.level / (9 if settings["template_version"] == "zh-v3" else 6), prompt=prompt, verifier="agent",
                   environment=env, answer=serialize(actions))
        # Rollouts reload the canonical JSON. Match their observation field order during SFT.
        records.append(parse_training_row(encode(row)))
    if effect and (len({r["prompt"] for r in records}) != 1 or
                   len({r["agent_metadata"]["environment_sha256"] for r in records}) != count):
        raise ValueError("Invalid counterfactual intervention")
    return records


class Isolation:
    """Index natural identities as well as declared IDs. ID questions may share templates."""
    def __init__(self):
        self.owners = defaultdict(dict)

    def admit(self, rows):
        local = defaultdict(set)
        for row in rows:
            m = row["agent_metadata"]
            if row["sample_id"] in local["sample_id"]:
                raise ValueError("Duplicate sample_id in group")
            for field in (*FIELDS, "environment_seed", "question_sha256", "entity"):
                local[field].add(m[field])
            local["source_document"].update(m["source_document"])
            local["prompt"].add(reward_question_key(row["prompt"]))
            if m["counterfactual_group"]:
                local["counterfactual_group"].add(m["counterfactual_group"])
        split = rows[0]["split"]
        # Reuse within a group is intentional. Reject collisions before any derived row exists.
        for field, keys in local.items():
            if any(key in self.owners[field] for key in keys):
                return False
        for field, keys in local.items():
            self.owners[field].update(dict.fromkeys(keys, split))
        return True


def groups(config):
    settings = parameters(config)
    schedule = random.Random(settings["seed"])
    # Changing a requested split size must not promote the next dev scene into train.
    streams = {split: random.Random(digest([settings["seed"], split])) for split in SPLITS}
    guard = Isolation()
    for split, label, family, effect in _plan(settings, schedule):
        for _ in range(100):
            scene = Scene.sample(streams[split], unseen=label == "OOD_ENTITY")
            rows = _group(scene, settings, split, label, family, effect)
            if guard.admit(rows):
                yield rows
                break
        else:
            raise ValueError(f"Exhausted unique source scenes for {split}/{family}")


def generate(config):
    from .views import reference
    for rows in groups(config):
        for row in rows:
            reference(row)
            yield row
