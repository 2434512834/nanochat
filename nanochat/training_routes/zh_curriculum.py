"""Plan a finite epoch of intact, weighted groups for local_recipe.

Weights describe group draws. Rows and assistant token shares are measured
after expansion, never substituted for one another. Replaying a group is
explicit and never advances the sampler during prefetch or gradient retries.
"""

from collections import Counter, defaultdict
import random


def group_order(rows, spec):
    from nanochat.local_recipe import _quotas

    if spec["field"] != "task" or len(spec["sources"]) != 1 or spec["sources"][0]["kind"] != "zh":
        raise ValueError("Grouped curriculum expects one manifest-bound Chinese source, field=task")
    if set(spec) - {"field", "sources", "seed", "weights", "phases", "samples", "max_exposures",
                    "repeat_limits", "coverage"}:
        raise ValueError("Unsupported option for a grouped curriculum")
    cap, phases = spec.get("max_exposures", 1), spec["phases"]
    if type(cap) is not int or cap < 1 or not isinstance(phases, list) or not phases:
        raise ValueError("Expected positive max_exposures and a nonempty phase list")
    members, tasks, difficulty = defaultdict(list), {}, {}
    seen = set()
    for i, row in enumerate(rows):
        group = row["group_id"]
        if tasks.setdefault(group, row["task"]) != row["task"]:
            raise ValueError("Group spans multiple tasks")
        if row["content"] in seen:
            raise ValueError("Duplicate training content")
        seen.add(row["content"])
        members[group].append(i)
        difficulty[group] = max(difficulty.get(group, 0), int(row["difficulty"]))
    labels = set(tasks.values())
    if set(spec["weights"]) != labels:
        raise ValueError("Task weights must match the dataset")
    rng = random.Random(spec["seed"])
    order, exposure, reports = [], Counter(), []
    for phase in phases:
        if set(phase) - {"levels", "groups", "weights", "replay"}:
            raise ValueError("Unknown curriculum phase option")
        levels = phase["levels"]
        replay = phase.get("replay", 0)
        if (not isinstance(levels, list) or not levels or len(set(levels)) != len(levels)
                or any(type(x) is not int or not 1 <= x <= 5 for x in levels)
                or type(replay) is not int or replay < 0):
            raise ValueError("Invalid difficulty or replay count")
        weights = phase.get("weights", spec["weights"])
        if not weights or not set(weights) <= labels:
            raise ValueError("Phase weights reference unknown tasks")
        quota = _quotas([{"task": k} for k in weights],
                        dict(field="task", weights=weights, samples=phase["groups"]))
        pools, prior = defaultdict(list), []
        for group, task in tasks.items():
            if exposure[group]:
                if exposure[group] < cap:
                    prior.append(group)
            elif difficulty[group] in levels:
                pools[task].append(group)
        if len(prior) < replay:
            raise ValueError("Not enough previously used groups within exposure limits")
        selected = rng.sample(prior, replay)
        for task, n in sorted(quota.items()):
            if len(pools[task]) < n:
                raise ValueError(f"{task}: need {n} unused groups at levels {levels}, found {len(pools[task])}")
            selected.extend(rng.sample(pools[task], n))
        rng.shuffle(selected)
        start = len(order)
        counts, tokens = Counter(), Counter()
        for group in selected:
            indices = members[group].copy()
            rng.shuffle(indices)
            order.extend(indices)
            exposure[group] += 1
            counts[tasks[group]] += 1
            tokens[tasks[group]] += sum(rows[i]["supervised"] for i in indices)
        reports.append(dict(start=start, stop=len(order), groups=dict(counts), replay=replay,
                            supervised=dict(tokens), supervised_share={k: n / sum(tokens.values())
                                                                       for k, n in tokens.items()}))
    return order, reports
