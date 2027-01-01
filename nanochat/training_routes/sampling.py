"""Stage sampling policies. No RNG independent from the checkpointed sampler."""
import math
import hashlib
import json
from array import array
import torch
from .admission import parse_training_json, parse_training_row
from .disk_examples import DiskExamples
from .fairness import checked_weight_total


def load_examples(path, encode, *, storage=None, expected_sha256=None):
    digest = hashlib.sha256()
    teachers = {}
    examples = [] if storage is None else DiskExamples(storage)
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            if line.strip():
                try:
                    row = parse_training_row(line)
                    examples.extend(encode(row))
                    teacher = row.get("teacher")
                    if isinstance(teacher, str) and teacher.strip():
                        teachers[teacher] = teachers.get(teacher, 0) + 1
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        raise ValueError(f"Stage input changed during loading after the split audit: {path}")
    if not examples:
        raise ValueError(f"{path}: no usable training examples")
    identity = {"path": str(path.resolve()), "sha256": digest.hexdigest()}
    if teachers:
        identity["teacher_counts"] = teachers
    return examples, identity


def sampling_schedule(path, names, steps):
    raw = path.read_bytes()
    phases = parse_training_json(raw)
    if not isinstance(phases, list) or not phases:
        raise ValueError("Sampling schedule must contain at least one phase")
    result = {}
    previous = 0
    for phase in phases:
        if not isinstance(phase, dict) or "start_step" not in phase or "weights" not in phase:
            raise ValueError("Each sampling phase requires start_step and weights")
        start, weights = phase["start_step"], phase["weights"]
        if type(start) is not int or not previous < start <= steps or (not result and start != 1):
            raise ValueError("Sampling phases must start at step 1 and increase within the training run")
        if not isinstance(weights, dict) or not weights or weights.keys() - names:
            raise ValueError("Each sampling phase needs weights for known task names")
        values = tuple(weights.values())
        checked_weight_total(values)
        result[start] = (tuple(weights), values)
        previous = start
    return result, {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}


# Bound device scalar retention even when --hard-candidates spans a large dataset.
_SCORE_BLOCK = 64


@torch.no_grad()
def highest_loss(candidates, objective, *, label):
    """Score in draw order. Keep the first maximum, including ties across blocks."""
    if not candidates:
        raise ValueError(f"No {label} candidates")
    best, best_score = 0, -math.inf
    for start in range(0, len(candidates), _SCORE_BLOCK):
        block = candidates[start:start + _SCORE_BLOCK]
        scores = torch.stack([objective(ex)[0].reshape(()) for ex in block]).tolist()
        for offset, score in enumerate(scores):
            if not math.isfinite(score):
                raise ValueError(f"Nonfinite {label} candidate loss at index {start + offset}")
            if score > best_score:
                best, best_score = start + offset, score
    return candidates[best]


def hard_window(sample, update, accumulation_steps, example_weight, group):
    """Hard sampling uses rank-local forwards. Merge errors into the normal weight reduction."""
    error = None
    try:
        examples = [sample(update) for _ in range(accumulation_steps)]
        weights = [example_weight(ex) for ex in examples]
    except Exception as exc:
        if group.size == 1:
            raise
        error = exc
        examples, weights = [], []
    total, failures = group.totals((sum(weights), error is not None))
    if failures:
        raise ValueError(f"Hard sampling failed on {failures} rank(s) at update {update}") from error
    return examples, weights, total


def _example_length(example):
    return max(len(x) for x, _ in example)


def supervised_tokens_per_example(datasets):
    """Measure CPT targets after overlap masking and data admission."""
    means = {}
    for name, examples in datasets.items():
        targets = sum(len(labels) - labels.count(-100) for ((_, labels),) in examples)
        if not targets:
            raise ValueError(f"No supervised tokens in {name}")
        means[name] = targets / len(examples)
    return means


def prepare_datasets(datasets, validation, args):
    by_length = args.sampler == "length"
    if args.data_guard == "off":
        if by_length:
            for dataset in datasets.values():
                dataset.sort(key=_example_length)
        return

    def key(example):
        identity = getattr(example, "info", {}).get("identity")
        return hashlib.sha256(json.dumps([identity, example], separators=(",", ":")).encode()).digest()

    held_out = {key(e) for group in validation if group for e in group}
    if getattr(args, "preference", None) and len(held_out) != sum(len(group) for group in validation if group):
        raise ValueError("Duplicate preference pairs cannot count toward validation gates")
    seen = set()
    for name, dataset in datasets.items():
        kept = array("Q") if args.data_guard == "dedup" else None
        # Capture survivor lengths during the mandatory guard scan. Sorting
        # indices then needs neither a second JSON pass nor resident examples.
        lengths = array("Q") if by_length and isinstance(dataset, DiskExamples) else None
        for index, example in enumerate(dataset):
            identity = key(example)
            if identity in held_out:
                raise ValueError(f"Validation leakage in {name}")
            if kept is not None:
                if identity in seen:
                    continue
                seen.add(identity)
                kept.append(index)
            if lengths is not None:
                lengths.append(_example_length(example))
        if not dataset or (kept is not None and not kept):
            raise ValueError(f"No samples remaining in {name}")
        if lengths is not None:
            order = sorted(range(len(lengths)), key=lengths.__getitem__)
            dataset.retain(order if kept is None else (kept[i] for i in order))
            del order  # Do not hold the Python index list while scanning the next source.
            continue
        if kept is not None and len(kept) != len(dataset):
            if isinstance(dataset, DiskExamples):
                dataset.retain(kept)
            else:
                dataset[:] = [dataset[i] for i in kept]
        if by_length:
            dataset.sort(key=_example_length)


def draw(dataset, rng, args, update, objective):
    if args.sampler == "uniform":
        return rng.choice(dataset)
    if args.sampler == "length":
        progress = 1 if args.steps == 1 else (update - 1) / (args.steps - 1)
        fraction = args.initial_fraction + (1 - args.initial_fraction) * progress
        return dataset[rng.randrange(min(len(dataset), math.ceil(len(dataset) * fraction)))]
    if args.sampler == "hard":
        candidates = rng.sample(dataset, min(args.hard_candidates, len(dataset)))
        return highest_loss(candidates, objective, label="hard")
    raise ValueError(args.sampler)
