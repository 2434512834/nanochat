"""Decide the next immutable training window from committed global progress only."""
from collections import Counter
from copy import deepcopy

from nanochat.local_recipe import digest


def _unit(v):
    if type(v) not in (float, int) or not 0 <= v <= 1:
        raise ValueError("Expected a score or fraction in [0,1]")
    return v


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("Progress counters must be nonnegative integers")
    return n


def _level(n):
    if type(n) is str and n in tuple("0123456"):
        n = int(n)
    if _count(n) > 6:
        raise ValueError("Expected level 0..6")
    return n


class Controller:
    """Pure window controller shared by SFT, document, Agent and rollout planners.

    A sample is a whole document or episode / reward group, never one rollout.
    """
    def __init__(self, config, state=None):
        self.config = deepcopy(config)
        if set(config) - {"mode", "initial_level", "thresholds", "promote", "retreat",
                          "basic_level", "basic_ratio", "hard_ratio", "protected_tasks", "protocol"}:
            raise ValueError("Unknown curriculum parameter")
        mode = config["mode"]
        if mode not in ("fixed", "steps", "tokens", "dev"):
            raise ValueError("Unknown curriculum clock")
        initial = _level(config.get("initial_level", 0))
        self.basic = _level(config.get("basic_level", 0))
        if "initial_level" in config:
            self.config["initial_level"] = initial
        if "basic_level" in config:
            self.config["basic_level"] = self.basic
        self.basic_ratio = _unit(config.get("basic_ratio", .1))
        self.hard_ratio = _unit(config.get("hard_ratio", 0))
        if self.basic > initial or not self.basic_ratio or self.basic_ratio + self.hard_ratio > 1:
            raise ValueError("Keep a positive basic allocation within the sampling budget")
        if mode in ("steps", "tokens"):
            times = [_count(n) for n in config["thresholds"]]
            if not times or times[0] <= 0 or times != sorted(set(times)) or len(times) + initial > 6:
                raise ValueError("Thresholds must be strictly increasing and end by level six")
        if mode == "dev" or "retreat" in config:
            if not config.get("protocol") or _unit(config["retreat"]) >= _unit(config["promote"]):
                raise ValueError("Require independent dev protocol and separated thresholds")
        binding = digest(self.config)
        self.state = (dict(config_sha256=binding, level=initial, steps=0, tokens=0,
                           hard=[], last_dev_step=None, retreats=0) if state is None else deepcopy(state))
        s = self.state
        s["level"] = _level(s["level"])
        if (s["config_sha256"] not in (binding, digest(config)) or s["level"] < self.basic
                or not isinstance(s["hard"], list) or any(not isinstance(k, str) for k in s["hard"])
                or (s["last_dev_step"] is not None and _count(s["last_dev_step"]) > s["steps"])):
            raise ValueError("Invalid or incompatible curriculum checkpoint")
        for k in ("steps", "tokens", "retreats"):
            _count(s[k])
        s["config_sha256"] = binding

    def state_dict(self):
        return deepcopy(self.state)

    def advance(self, *, steps, tokens, observation=None):
        s, cfg = self.state_dict(), self.config
        if _count(steps) < s["steps"] or _count(tokens) < s["tokens"]:
            raise ValueError("Progress moved backwards")
        if steps == s["steps"] and tokens != s["tokens"]:
            raise ValueError("Only successful updates can advance effective tokens")
        s.update(steps=steps, tokens=tokens)
        mode = cfg["mode"]
        if mode in ("steps", "tokens"):
            target = cfg.get("initial_level", 0) + sum(s[mode] >= n for n in cfg["thresholds"])
            s["level"] = max(self.basic, target - s["retreats"])
        if observation is not None:
            if (observation.get("split") != "dev" or observation.get("fixture", False)
                    or not cfg.get("protocol") or observation.get("protocol") != cfg["protocol"]
                    or observation.get("step") != steps or steps == s["last_dev_step"]):
                raise ValueError("Require a fresh, bound dev observation at this update")
            score = _unit(observation["score"])
            if score < cfg["retreat"] and s["level"] > self.basic:
                s["level"] -= 1
                s["retreats"] += 1
            elif score >= cfg["promote"] and mode == "dev":
                s["level"] = min(6, s["level"] + 1)
            s["last_dev_step"] = steps
        self.state = s
        return self.state_dict()

    def record_hard(self, rows):
        # Dev/test examples must never become replay candidates.
        hard = set()
        for row in rows:
            if row["split"] != "train" or not isinstance(row["sample_id"], str) or not row["sample_id"]:
                raise ValueError("Only identified training examples may enter hard replay")
            hard.add(row["sample_id"])
        self.state["hard"] = sorted(hard)

    def eligible(self, row):
        if row.get("split", "train") != "train":
            raise ValueError("A held-out record cannot be scheduled")
        return _level(row["difficulty"]) <= self.state["level"]

    def prioritize(self, rows, indices, hard=None):
        hard = set(self.state["hard"]) if hard is None else hard
        bins = {"basic": [], "hard": [], "current": []}
        for i in indices:
            row = rows[i]
            if not self.eligible(row):
                continue
            key = ("basic" if _level(row["difficulty"]) <= self.basic else
                   "hard" if row["sample_id"] in hard else "current")
            bins[key].append(i)
        weights = dict(basic=self.basic_ratio, hard=self.hard_ratio,
                       current=1-self.basic_ratio-self.hard_ratio)
        served = Counter()
        while any(bins.values()):
            if bins["basic"] and served["basic"] < self.basic_ratio * (served.total()+1):
                key = "basic"
            else:
                key = max((k for k, entries in bins.items() if entries),
                          key=lambda k: (weights[k] * (served.total()+1) - served[k], k == "basic"))
            yield bins[key].pop()
            served[key] += 1

    def agent_phase(self):
        """One frozen window in the native AgentCurriculum schema."""
        return dict(phases=[dict(start_step=1, levels={str(i): 1 for i in range(self.state["level"]+1)})],
                    basic_replay=self.basic_ratio, hard_replay=self.hard_ratio)

    def rollout_groups(self, rows, *, seed, budget):
        """Choose intact related prompts before the existing RLVR sampler fans out rollouts."""
        import random
        if type(seed) is not int or not _count(budget):
            raise ValueError("Expected integer seed and positive group count")
        groups, labels = {}, {}
        for i, row in enumerate(rows):
            if row.get("split") != "train":
                raise ValueError("Only training groups are eligible")
            meta = row.get("agent_metadata", {})
            key = row.get("group_id") or row["sample_id"]
            level = _level(meta.get("difficulty", row.get("difficulty")))
            task = meta.get("task_family", row.get("task", row.get("domain")))
            if not key or not task:
                raise ValueError("Missing rollout group identity")
            entry = labels.setdefault(key, dict(task=task, difficulty=level, sample_id=key))
            if entry["task"] != task:
                raise ValueError("Rollout group spans multiple tasks")
            entry["difficulty"] = max(entry["difficulty"], level)
            groups.setdefault(key, []).append(i)
        keys = list(groups)
        random.Random(seed).shuffle(keys)
        selected = list(self.prioritize(labels, keys))[:budget]
        if len(selected) != budget:
            raise ValueError("Insufficient eligible rollout groups")
        self.check_retention(labels, selected)
        return [groups[k] for k in selected]

    def check_retention(self, rows, order):
        selected = [rows[i] for i in order]
        basic = sum(_level(r["difficulty"]) <= self.basic for r in selected)
        missing = set(self.config.get("protected_tasks", [])) - {r["task"] for r in selected}
        if not selected or basic < len(selected) * self.basic_ratio or missing:
            raise ValueError(f"Insufficient basic replay ({basic}/{len(selected)}) or protected tasks {missing}")


def regression_guard(policy, before, after):
    """Select a candidate ID only. Physical activation remains with the cycle's checkpoint manager."""
    if not policy.get("enabled", False):
        return {"action": "disabled"}
    if (before.get("split") != "dev" or after.get("split") != "dev"
            or any(not before.get(k) or before[k] != after[k] for k in ("protocol", "suite_sha256"))
            or not before.get("checkpoint_id") or not after.get("checkpoint_id")
            or before.get("fixture") or after.get("fixture")):
        raise ValueError("Promotion requires comparable non-fixture dev snapshots")
    tasks = policy["protected_tasks"]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Protected task names must be nonempty and unique")
    delta = {k: _unit(after["scores"][k]) - _unit(before["scores"][k]) for k in tasks}
    limits = policy["max_regression"]
    failed = [k for k, d in delta.items() if d < -_unit(limits[k] if isinstance(limits, dict) else limits)]
    targets = policy.get("improvement_tasks", tasks)
    if not targets or not set(targets) <= delta.keys():
        raise ValueError("Unknown improvement task")
    improved = [delta[k] >= _unit(policy["min_improvement"]) for k in targets]
    rule, rollback = policy["promotion_rule"], policy["rollback_rule"]
    if rule not in ("any", "all") or rollback not in ("retain", "stop", "previous"):
        raise ValueError("Unknown promotion or rollback rule")
    promote = not failed and (any(improved) if rule == "any" else all(improved))
    action = "promote" if promote else rollback
    return dict(action=action, stop=action in ("stop", "previous"), delta=delta, regressed=failed,
                candidate=after["checkpoint_id"], retain=True,
                selected_checkpoint=(after if promote else before)["checkpoint_id"])


def replay_weights(policy, current, history):
    """Turn per-stage replay policy into weights for the existing source_id mixer."""
    from nanochat.training_routes.fairness import checked_weight_total
    if not policy.get("enabled", False):
        return {k: src["weight"] for k, src in current.items()}
    ratio = _unit(policy["replay_ratio"])
    if ratio == 1 or current.keys() & history.keys():
        raise ValueError("Current and replay sources must be distinct, with positive new mass")
    result = {}
    for items, share in ((current, 1-ratio), (history, ratio)):
        if share:
            if any(src["split"] != "train" for src in items.values()):
                raise ValueError("Replay requires training data")
            total = checked_weight_total([src["weight"] for src in items.values()])
            result.update({k: share*(src["weight"]/total) for k, src in items.items()})
    checked_weight_total(tuple(result.values()))
    return result


def stage_guard(policies, gates, domains, record, previous):
    """Supplement existing gates using the same measured dev domains as training_cycle."""
    if not any(p.get("enabled", False) for p in policies.values()):
        return True
    scores = Counter()
    sizes = Counter()
    for gate, table in zip(gates, domains, strict=True):
        if gate.get("split", "dev") != "dev" or not table:
            raise ValueError("Stage protection needs per-domain development results")
        for name, values in table.items():
            correct, count = _count(values["correct"]), _count(values["total"])
            if not count or correct > count:
                raise ValueError("Invalid dev denominator")
            scores[name] += correct
            sizes[name] += count
    snapshot = dict(split="dev", checkpoint_id=record["checkpoint_id"],
                    suite_sha256=digest([g["sha256"] for g in gates]),
                    protocol=digest([gates, dict(sizes)]),
                    scores={k: scores[k]/n for k, n in sizes.items()})
    record["protection_snapshot"] = snapshot
    policy = policies.get(record.get("name"), policies.get(record["mode"], {}))
    if not policy.get("enabled", False):
        return True
    if not previous or not previous.get("protection_snapshot"):
        raise ValueError("No bound parent development scores for protected stage")
    decision = regression_guard(policy, previous["protection_snapshot"], snapshot)
    record["regression_guard"] = decision
    return decision["action"] == "promote"


def checkpoint_curriculum(plan, step, targets):
    policy = plan["spec"]["allocation"]["curriculum"]
    controller = Controller(**policy)
    initial = controller.state_dict()
    current = controller.advance(steps=initial["steps"] + step, tokens=initial["tokens"] + targets)
    return dict(config=controller.config, state=current)
