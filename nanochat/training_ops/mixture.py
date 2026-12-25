"""Audit finite local epochs and adapt *future* frozen plans from development data."""
from collections import Counter, defaultdict
import math
from pathlib import Path

from nanochat.local_recipe import digest


def enabled(spec):
    return bool({"weight_unit", "source_limits", "min_task_supervised", "data_quality",
                 "max_weight_error", "adaptation", "freeze_sources", "allocation"}.intersection(spec))


def source_files(spec):
    from eval.fixed_scoring import sha256_file
    from nanochat.dataset import get_parquet_paths
    result = {}
    owners = {}
    for source in spec["sources"]:
        root = Path(source["path"]).resolve(strict=True)
        key = source["id"]
        if source["kind"] == "lccc":
            paths = [Path(p) for split in ("train", "val") for p in get_parquet_paths(split, root)]
        else:
            from nanochat.training_ops.recipe_sources import source_paths
            paths = source_paths(source)
        manifest = root / "manifest.json"
        if manifest.exists():
            paths.append(manifest)
        hashes = {}
        for path in paths:
            if path != path.resolve(strict=True) or not path.is_relative_to(root):
                raise ValueError(f"Unexpected source link: {path}")
            name = path.relative_to(root).as_posix()
            hashes[name] = sha256_file(path)
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            if identity in owners:
                raise ValueError(f"{path} already supplied by {owners[identity]}")
            owners[identity] = key
        if "review" in source:
            from nanochat.training_ops.recipe_sources import review_paths
            for path in review_paths(source):
                if path.is_symlink():
                    raise ValueError("Unexpected review link")
                hashes["review/" + path.name] = sha256_file(path)
        if "files" in source and source["files"] != hashes:
            raise ValueError(f"Source {key} SHA256 mismatch")
        if "manifest_sha256" in source and source["manifest_sha256"] != hashes.get("manifest.json"):
            raise ValueError(f"Source {key} manifest mismatch")
        result[key] = hashes
    return result


def _fraction(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a fraction")
    return value


def _minimum(key, value, minimum):
    if type(minimum) is not int or minimum < 0:
        raise ValueError(f"{key}: invalid minimum {minimum}")
    if value < minimum:
        raise ValueError(f"{key}: required={minimum}, actual={value}, missing={minimum-value}")


def _shares(spec, distribution):
    field = spec["field"]
    unit = spec.get("weight_unit", "samples")
    weights = spec["weights"]
    tolerance = _fraction(spec.get("max_weight_error", 1 if unit == "samples" else .05), "max_weight_error")
    from fractions import Fraction
    values = {k: Fraction(str(v)) for k, v in weights.items()}
    total = sum(values.values())
    errors = {}
    for key, weight in values.items():
        row = distribution[field].get(key, {})
        actual = row.get(unit + "_share", 0)
        target = float(weight / total)
        if (weight > 0 and not row.get("supervised")) or abs(actual - target) > tolerance:
            raise ValueError(f"{field}={key}: {unit} target={target}, actual={actual}, tolerance={tolerance}")
        errors[key] = dict(target=target, actual=actual, deviation=actual-target)
    return errors


def audit(plan, train, selected, dev, frozen):
    spec = plan["spec"]
    limits = spec.get("source_limits", {})
    if set(limits) - set(frozen):
        raise ValueError("Unknown source in source_limits")
    rows = defaultdict(list)
    for split, records in (("train", train), ("dev", dev), ("selected", selected)):
        for row in records:
            rows[split, row["source_id"]].append(row)
    coverage, sources = {}, []
    for src in spec["sources"]:
        key = src["id"]
        pool, taken = rows["train", key], rows["selected", key]
        bounds = limits.get(key, {})
        if set(bounds) - {"min_coverage", "min_documents", "max_exposures", "min_supervised"}:
            raise ValueError(f"{key}: invalid source limits")
        n = len({row["sample_id"] for row in taken})
        optional = key in spec.get("allocation", {}).get("supplements", [])
        _minimum(f"{key} coverage", n, max(int(not optional), math.ceil(len(pool) * _fraction(
            bounds.get("min_coverage", 0), "min_coverage"))))
        counts = Counter(r["sample_id"] for r in taken)
        cap = bounds.get("max_exposures", spec.get("caps", {}).get("sample_id", 1))
        if type(cap) is not int or cap < 1 or max(counts.values(), default=0) > cap:
            raise ValueError(f"{key}: max_exposures={cap}, observed={max(counts.values())}")
        docs = {str(r["document_id"]) for r in taken if type(r.get("document_id")) in (str, int)
                and str(r["document_id"]).strip()}
        _minimum(f"{key} independent documents", len(docs), bounds.get("min_documents", 0))
        supervised = sum(r["supervised"] for r in taken)
        _minimum(f"{key} supervised", supervised, bounds.get("min_supervised", int(not optional)))
        coverage[key] = dict(available=len(pool), unique=n, fraction=n/len(pool),
                             documents=len(docs) if docs else None, draws=len(taken),
                             repeats=len(taken)-n, task_counts=dict(Counter(r["task"] for r in taken)),
                             supervised=supervised, inputs=sum(r["inputs"] for r in taken),
                             dataset_version=src.get("dataset_version"), origin=src.get("origin", "UNKNOWN"),
                             unique_contents=len({r["content"] for r in taken}))
        for split in ("train", "dev"):
            sources.append(dict(src, source_id=key, split=split, rows=rows[split, key]))
    for task, minimum in spec.get("min_task_supervised", {}).items():
        _minimum(f"task {task}", plan["distribution"]["task"].get(task, {}).get("supervised", 0), minimum)
    result = dict(files=frozen, coverage=coverage, shares=realized_shares(plan, plan["distribution"]))
    if "data_quality" in spec:
        from nanochat.training_ops.quality import audit_rows
        quality = audit_rows(sources, options=spec["data_quality"])
        if quality["status"] not in {"READY", "READY_WITH_WARNINGS"}:
            raise ValueError(f"Mixture quality blocked: {quality['blockers']}")
        result["quality"] = dict(status=quality["status"], leakage=quality["leakage"],
                                 warnings=quality["warnings"], origins=quality["origins"])
    return result


def realized_shares(plan, actual):
    if "allocation" in plan:
        from nanochat.training_ops.allocation import check_shares
        return check_shares(plan, actual)
    return _shares(plan["spec"], actual)


def compare_committed(plan, actual):
    for field, groups in plan["distribution"].items():
        if set(groups) != set(actual[field]):
            raise ValueError(f"Committed {field} coverage changed")
        for name, target in groups.items():
            for metric in ("samples", "supervised", "repeated"):
                if actual[field][name][metric] != target[metric]:
                    raise ValueError(f"{name}: committed {metric} disagrees with frozen epoch")
    return realized_shares(plan, actual)


def adapt(plan, observation, config):
    """Single bounded reweighting at a completed epoch, before freezing its successor."""
    from nanochat.offline_mixture import bounded_weights
    if config.get("enabled") is not True or "phases" in plan["spec"]:
        raise ValueError("Adaptation requires explicit enablement and an ungrouped epoch")
    if (observation.get("split") != "dev" or observation.get("fixture", False)
            or observation["recipe_sha256"] != plan["recipe_sha256"]
            or not observation.get("protocol") or observation.get("tokenizer") != plan["tokenizer"]):
        raise ValueError("Expected non-fixture development signals for this tokenizer and recipe")
    spec = plan["spec"]
    history = spec.get("adaptation", [])
    expected = config.get("protocol")
    if (expected is not None and observation["protocol"] != expected
            or history and observation["protocol"] != history[-1]["signals"]["protocol"]):
        raise ValueError("Development protocol changed between adaptation epochs")
    epoch = observation["epoch"]
    period, cooldown = config.get("period", 1), config.get("cooldown", 0)
    if (any(type(n) is not int for n in (period, cooldown, epoch)) or period <= 0 or cooldown < 0
            or epoch < 1 or epoch % period or (history and epoch-history[-1]["epoch"] <= cooldown)):
        raise ValueError("Not an eligible adaptation boundary")
    prior = {key: float(w) for key, w in spec["weights"].items()}
    total = math.fsum(prior.values())
    prior = {key: w / total for key, w in prior.items()}
    signals = observation["labels"]
    if signals.keys() != prior.keys():
        raise ValueError("Missing or additional development labels")
    scores, quality = {}, {}
    for key, values in signals.items():
        quality[key] = values["quality_approved"]
        if quality[key] is not True:
            raise ValueError(f"{key}: review quality before adaptation")
        loss = values.get("loss", 0)
        if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
            raise ValueError("Invalid loss")
        terms = {k: _fraction(values[k], k) for k in
                 ("accuracy", "progress", "regression", "difficulty", "repeat", "supervision", "coverage")}
        if terms["repeat"] > _fraction(config.get("max_repeat", 1), "max_repeat"):
            raise ValueError(f"{key}: repeat cap exceeded")
        scores[key] = ((1-terms["accuracy"] + terms["regression"] + 1-terms["coverage"]
                        + terms["difficulty"] + loss/(1+loss)) * (1-terms["repeat"])
                       * terms["supervision"] * (1-terms["progress"]))
    low, high = config.get("low", .01), config.get("high", .9)
    proposal = bounded_weights(prior, scores, quality, low=low, high=high, rate=config.get("rate", .25))
    smoothing = _fraction(config.get("smoothing", .5), "smoothing")
    change = _fraction(config.get("max_change", .05), "max_change")
    floors = config.get("protected", {})
    if set(floors) - set(prior):
        raise ValueError("Unknown protected domain")
    # A single interpolation factor preserves unit mass, including protected floors.
    for key, weight in prior.items():
        floor = max(low, _fraction(floors.get(key, 0), "protected floor"))
        if not floor <= weight <= high:
            raise ValueError(f"{key}: prior outside configured bounds")
        delta = proposal[key] - weight
        if delta:
            smoothing = min(smoothing, change / abs(delta))
        if delta < 0:
            smoothing = min(smoothing, (weight-floor) / -delta)
    updated = {k: w + smoothing*(proposal[k]-w) for k, w in prior.items()}
    entry = dict(epoch=epoch, prior=prior, updated=updated, scores=scores,
                 signals=observation, config=config, observation_sha256=digest(observation))
    return dict(spec, weights=updated, adaptation=[*history, entry])
