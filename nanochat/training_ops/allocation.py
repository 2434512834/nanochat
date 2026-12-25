"""Optional constraints on the existing immutable local SFT epoch.

Draws are global, before rank striding. Budget input tokens conservatively include
the last EOS, even when the final shifted input will fall outside the packed row.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import math

from nanochat.training_routes.fairness import FairSampler, checked_weight_total


class InsufficientData(ValueError):
    def __init__(self, detail):
        self.detail = detail
        super().__init__(f"INSUFFICIENT_DATA: {detail}")


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive integer budget")
    return n


def _ratio(x):
    if type(x) not in (float, int) or not 0 <= x <= 1:
        raise ValueError("Expected a fraction in [0,1]")
    return Fraction(str(x))


def _targets(spec, cfg):
    weights = spec["weights"]
    checked_weight_total(tuple(weights.values()))
    t = cfg.get("temperature", 1)
    if type(t) not in (int, float) or not 0 < t < math.inf:
        raise ValueError("Invalid sampling temperature")
    maximum = max(weights.values())
    raw = {k: v if t == 1 else (v / maximum) ** (1 / t) for k, v in weights.items()}
    if any(weights[k] and not w for k, w in raw.items()):
        raise ValueError("Temperature collapses a positive weight")
    checked_weight_total(tuple(raw.values()))
    total = sum(Fraction(str(v)) for v in raw.values())
    shares = {k: Fraction(str(v)) / total for k, v in raw.items()}
    if (set(cfg.get("min_ratio", {})) | set(cfg.get("max_ratio", {}))) - weights.keys():
        raise ValueError("Unknown allocation bound")
    for k, w in shares.items():
        if not _ratio(cfg.get("min_ratio", {}).get(k, 0)) <= w <= _ratio(cfg.get("max_ratio", {}).get(k, 1)):
            raise ValueError(f"{k}: target violates declared share bounds")
    return shares


def check_shares(plan, distribution):
    spec = plan["spec"]
    unit = spec.get("weight_unit", "samples")
    groups = distribution[spec["field"]]
    cfg = spec["allocation"]
    policy = cfg.get("shortfall", "stop")
    shares = _targets(spec, cfg)
    tolerance = _ratio(spec.get("max_weight_error", .05))
    report = {}
    for k, target in shares.items():
        row = groups.get(k, {})
        actual = row.get(unit + "_share", 0)
        if target and not row.get("supervised"):
            raise InsufficientData(f"{k}: positive weight without supervision")
        lo = float(_ratio(cfg.get("min_ratio", {}).get(k, 0)))
        hi = float(_ratio(cfg.get("max_ratio", {}).get(k, 1)))
        if not lo <= actual <= hi:
            raise InsufficientData(f"{k}: realized share {actual} outside [{lo}, {hi}]")
        error = actual - float(target)
        if abs(error) > float(tolerance) and (policy == "stop" or not plan["allocation"]["shortages"]):
            raise InsufficientData(f"{k}: {unit} share deviates by {error}")
        report[k] = dict(target=float(target), actual=actual, deviation=error)
    return report


def allocate(rows, spec):
    cfg = spec["allocation"]
    field = spec["field"]
    unit = spec.get("weight_unit", "samples")
    if (field not in {"task", "domain", "source_id", "difficulty", "quality_bucket", "training_stage"}
            or unit not in {"samples", "inputs", "supervised"} or "phases" in spec):
        raise ValueError("Unsupported allocation axis, unit or grouped phase combination")
    if set(cfg) - {"sample_budget", "temperature", "min_ratio", "max_ratio", "shortfall",
                   "task_budgets", "source_budgets", "global_budget", "max_repeats",
                   "supplements", "curriculum"}:
        raise ValueError("Unknown allocation parameter")
    total = _positive(cfg.get("sample_budget", spec["samples"]))
    policy = cfg.get("shortfall", "stop")
    if policy not in {"stop", "reduce", "redistribute"}:
        raise ValueError("Unknown shortfall policy")
    caps = {"sample_id": 1, "cluster": 1, "content": 1, **spec.get("caps", {})}
    if set(caps) != {"sample_id", "cluster", "content"}:
        raise ValueError("Unknown exposure cap")
    for v in caps.values():
        _positive(v)
    if "max_repeats" in cfg:
        n = cfg["max_repeats"]
        if type(n) is not int or n < 0:
            raise ValueError("Invalid max_repeats")
        caps["sample_id"] = min(caps["sample_id"], 1 + n)
    shares = _targets(spec, cfg)
    labels = {r[field] for r in rows}
    if labels != shares.keys():
        raise InsufficientData(f"Label mismatch: {labels ^ shares.keys()}")
    limits = {}
    for axis, budgets in (("task", cfg.get("task_budgets", {})), ("source_id", cfg.get("source_budgets", {})),
                          ("global", {"all": cfg.get("global_budget", {})})):
        if axis != "global" and budgets.keys() - {r[axis] for r in rows}:
            raise ValueError(f"Unknown {axis} budget")
        for key, budget in budgets.items():
            if budget.keys() - {"inputs", "supervised", "samples"}:
                raise ValueError("Unknown token budget unit")
            for metric, limit in budget.items():
                limits[axis, key, metric] = _positive(limit)
    exposure, charged, spent, used = defaultdict(Counter), Counter(), Counter(), Counter()
    sources = {src["id"]: src for src in spec["sources"]}
    supplements = set(cfg.get("supplements", []))
    if any(sources[k].get("origin") != "SYNTHETIC" for k in supplements):
        raise ValueError("Only explicitly approved synthetic sources may supplement a pool")
    pools = defaultdict(list)
    hard = set()
    if "curriculum" in cfg:
        from nanochat.training_ops.curriculum import Controller
        controller = Controller(**cfg["curriculum"])
        hard = set(controller.state["hard"])
    else:
        controller = None
    for i, row in enumerate(rows):
        if controller and not controller.eligible(row):
            continue
        pools[row[field], row["source_id"] in supplements].append(i)

    sampler = FairSampler(spec["seed"])

    def candidates(k):
        for extra in (False, True):
            pool = pools[k, extra]
            if not pool:
                continue
            for epoch in range(caps["sample_id"]):
                start, stride = sampler.permutation(k, len(pool), epoch)
                indices = (pool[(start + stride * p) % len(pool)] for p in range(len(pool)))
                if controller:
                    indices = controller.prioritize(rows, indices, hard)
                admitted = False
                for i in indices:
                    row = rows[i]
                    if any(exposure[key][row[key]] >= limit for key, limit in caps.items()):
                        continue
                    bound = spec.get("source_limits", {}).get(row["source_id"], {}).get("max_exposures")
                    if bound is not None and exposure["sample_id"][row["sample_id"]] >= _positive(bound):
                        continue
                    costs = {(axis, key, metric): value
                             for axis, key in (("global", "all"), ("task", row["task"]), ("source_id", row["source_id"]))
                             for metric, value in (("samples", 1), ("inputs", row["inputs"]+1),
                                                   ("supervised", row["supervised"]))
                             if (axis, key, metric) in limits}
                    if any(spent[k] + n > limits[k] for k, n in costs.items()):
                        continue
                    admitted = True
                    yield i, costs
                if not admitted:
                    break

    queues = {k: candidates(k) for k, w in shares.items() if w}
    order, shortages = [], {}
    while len(order) < total and queues:
        key = min(queues, key=lambda k: (charged[k] / shares[k], -shares[k], k))
        item = next(queues[key], None)
        if item is None:
            shortages[key] = dict(samples=used[key], charged_units=charged[key], requested_samples=total,
                                  reason="eligible_pool_or_budget_exhausted")
            if policy == "stop":
                raise InsufficientData(shortages)
            if policy == "reduce":
                break
            del queues[key]
            continue
        i, costs = item
        row = rows[i]
        for name in caps:
            exposure[name][row[name]] += 1
        spent.update(costs)
        charged[key] += 1 if unit == "samples" else row[unit]
        used[key] += 1
        order.append(i)
    if not order or any(w and not used[k] for k, w in shares.items()):
        raise InsufficientData(dict(shortages=shortages, samples=dict(used)))
    if controller:
        controller.check_retention(rows, order)
    report = dict(status="INSUFFICIENT_DATA" if shortages else "ALLOCATED", shortages=shortages,
                  sampling_weight={k: float(w) for k, w in shares.items()}, requested_samples=total,
                  budget_usage=[dict(axis=a, label=k, unit=u, limit=v, charged=spent[a,k,u])
                                for (a,k,u), v in sorted(limits.items())])
    return order, report, dict(spec, samples=len(order), allocation=dict(cfg, sample_budget=total))


def exposure_report(plan, actual=None):
    """None indicates a plan without observed training. A zero draw is a real measurement."""
    report = {}
    axis = plan["spec"]["field"]
    for field, groups in plan["distribution"].items():
        report[field] = {}
        for label, target in groups.items():
            row = actual.get(field, {}).get(label, {}) if actual is not None else None
            result = dict(planned_samples=target["samples"], planned_supervised_tokens=target["supervised"],
                          sampling_weight=plan["allocation"]["sampling_weight"][label] if axis == field else None)
            if row is not None:
                count = row.get("samples", 0)
                unique = row.get("unique_samples", 0)
                result.update(actual_samples=count, input_tokens=row.get("inputs", 0),
                              assistant_tokens=row.get("assistant_tokens", 0),
                              supervised_tokens=row.get("supervised", 0),
                              masked_tokens=row.get("inputs", 0) - row.get("supervised", 0),
                              unique_samples=unique, repeat_count=count-unique,
                              effective_epochs=count / target["available_samples"],
                              actual_token_ratio=row.get("supervised_share", 0),
                              actual_input_ratio=row.get("inputs_share", 0))
            report[field][label] = result
    return report
