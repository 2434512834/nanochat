"""Optional single-device agent curriculum, advanced only at update boundaries."""
from collections import defaultdict
import math

from .admission import parse_training_row
from .fairness import checked_weight_total


def _weights(raw, label, levels=False):
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Expected nonempty {label} weights")
    if levels and raw.keys() - set("0123456789"):
        raise ValueError("Agent levels are 0..9")
    checked_weight_total(tuple(raw.values()))
    return {int(k) if levels else k: v for k, v in raw.items() if v}


def read_curriculum(path, steps, mode):
    config = parse_training_row(path.read_bytes())
    if config.keys() - {"phases", "family_weights", "dev", "hard_replay", "basic_replay"}:
        raise ValueError("Unknown agent curriculum setting")
    phases = config.get("phases")
    if not isinstance(phases, list) or not phases:
        raise ValueError("Expected agent curriculum phases")
    last = 0
    for phase in phases:
        start = phase.get("start_step")
        if set(phase) != {"start_step", "levels"} or type(start) is not int or not last < start <= steps:
            raise ValueError("Agent phases must have increasing start_step within the training run")
        if not last and start != 1:
            raise ValueError("First agent phase must start at step 1")
        _weights(phase["levels"], "level", True)
        last = start
    if "family_weights" in config:
        _weights(config["family_weights"], "family")
    for field in ("hard_replay", "basic_replay"):
        if type(config.get(field, 0)) not in (int, float) or not 0 <= config.get(field, 0) <= 1:
            raise ValueError(f"{field} must be in [0,1]")
    if "dev" in config:
        dev = config["dev"]
        if (mode != "rlvr" or len(phases) != 1 or set(dev) != {"every", "threshold", "initial_level"}
                or type(dev["every"]) is not int or dev["every"] < 1
                or type(dev["threshold"]) not in (int, float) or not 0 <= dev["threshold"] <= 1
                or type(dev["initial_level"]) is not int or dev["initial_level"] not in range(10)):
            raise ValueError("Dev promotion needs one RLVR phase, every, threshold and initial_level")
    return config


def least_served(names, weights, counts):
    """Target shares by supervised tokens instead of draws, with stable ties."""
    checked_weight_total(weights)
    candidates = [(counts.get(name, 0) / w, i, name) for i, (name, w) in
                  enumerate(zip(names, weights, strict=True)) if w > 0]
    if not all(math.isfinite(ratio) for ratio, _, _ in candidates):
        raise ValueError("Invalid relative token share")
    return min(candidates)[2]


class AgentCurriculum:
    def __init__(self, config, datasets):
        self.config = config
        self.dev = config.get("dev")
        self.bins = {}
        self.weights = _weights(config["family_weights"], "family") if "family_weights" in config else {}
        self.ceiling = max(6, max(int(k) for phase in config["phases"] for k in phase["levels"]))
        self.state = dict(level=self.dev["initial_level"] if self.dev else self.ceiling,
                          tokens={}, hard={}, promotions=[])
        for split, data in datasets.items():
            bins = defaultdict(lambda: defaultdict(list))
            for i, ex in enumerate(data):
                info = getattr(ex, "info", {})
                if "level" not in info:
                    raise ValueError("Agent curriculum requires labeled agent_metadata on every row")
                bins[info["level"]][info["family"]].append(i)
            self.bins[split] = bins

    def draw(self, split, data, rng, update):
        phase = next(p for p in reversed(self.config["phases"]) if p["start_step"] <= update)
        bins = self.bins[split]
        eligible = {k: w for k, w in _weights(phase["levels"], "level", True).items()
                    if k <= self.state["level"] and k in bins and
                    (not self.weights or self.weights.keys() & bins[k].keys())}
        if not eligible:
            raise ValueError(f"No eligible task in {split} for agent phase {phase['start_step']}")
        levels = list(eligible)
        if rng.random() < self.config.get("basic_replay", 0):
            level = min(levels)
        else:
            level = rng.choices(levels, weights=list(eligible.values()))[0]
        families = bins[level]
        if self.weights:
            names = [f for f in self.weights if f in families]
            family = least_served(names, [self.weights[f] for f in names], self.state["tokens"])
        else:
            family = rng.choice(list(families))
        indices = families[family]
        key = f"{split}/{level}/{family}"
        hard = self.state["hard"].get(key)
        index = hard if hard is not None and rng.random() < self.config.get("hard_replay", 0) else rng.choice(indices)
        return data[index], (key, index, family)

    def record(self, draws, costs, failures):
        for (key, index, family), cost, failed in zip(draws, costs, failures, strict=True):
            tokens = self.state["tokens"]
            tokens[family] = tokens.get(family, 0) + cost
            if failed:
                self.state["hard"][key] = index
            elif self.state["hard"].get(key) == index:
                del self.state["hard"][key]

    def promote(self, update, evaluate):
        if self.dev and update % self.dev["every"] == 0 and self.state["level"] < self.ceiling:
            accuracy = evaluate()["validation"]["verified_accuracy"]
            if accuracy >= self.dev["threshold"]:
                self.state["level"] += 1
            self.state["promotions"].append(dict(update=update, accuracy=accuracy, level=self.state["level"]))
