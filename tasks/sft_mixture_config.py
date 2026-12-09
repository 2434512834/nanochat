"""
JSON-configurable SFT data mixtures.

An explicit JSON file selects the Task objects used by chat_sft.py.
"""

import math
import random
from bisect import bisect_left

from nanochat.fingerprints import strict_json_loads
from nanochat.data_quality.text_cleaning import DEFAULT_SFT_TEXT_PROFILE, TEXT_PROFILES

TASK_NAMES = {"smoltalk", "mmlu", "local_sft"}
SLICE_KEYS = {"start", "stop", "step"}
WEIGHT_UNITS = {"examples", "effective_tokens"}
TOP_LEVEL_KEYS = {
    "train",
    "val",
    "train_epoch_size",
    "val_epoch_size",
    "seed",
    "token_estimate_samples",
    "train_weight_unit",
    "val_weight_unit",
}
COMMON_ENTRY_KEYS = {"task", "type", "repeat", "weight", *SLICE_KEYS}
TASK_ENTRY_KEYS = {
    "smoltalk": {"split"},
    "mmlu": {"subset", "split"},
    "local_sft": {"path", "format", "text_profile"},
}
HUB_TASK_VIEWS = {
    "smoltalk": ("HuggingFaceTB/smol-smoltalk", "default", "train"),
    "mmlu": ("cais/mmlu", "all", "auxiliary_train"),
}


def load_mixture_config(path):
    with open(path, "rb") as f:
        config = strict_json_loads(f.read(), source=path)
    return normalize_mixture_config(config, source=path)


def normalize_mixture_config(config, source="<config>"):
    if not isinstance(config, dict):
        raise ValueError(f"{source}: SFT mixture config must be a JSON object")
    unknown = sorted(set(config) - TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"{source}: unknown top-level field(s): {', '.join(unknown)}")
    normalized = {}
    for split in ("train", "val"):
        entries = config.get(split, [])
        if not isinstance(entries, list):
            raise ValueError(f"{source}: {split} must be a list")
        normalized[split] = [
            normalize_entry(
                entry,
                source=f"{source}:{split}[{i}]",
                mixture_split=split,
            )
            for i, entry in enumerate(entries)
        ]
        if any("weight" in entry for entry in normalized[split]):
            _checked_weight_sum(
                [float(entry.get("weight", entry["repeat"])) for entry in normalized[split]],
                f"{source}: {split} target mixture weights",
            )
    if not normalized["train"]:
        raise ValueError(f"{source}: train mixture cannot be empty")
    validate_hub_train_val_disjoint(normalized, source=source)
    normalized["settings"] = normalize_settings(config, source=source)
    return normalized


def _hub_view_identity(entry):
    defaults = HUB_TASK_VIEWS.get(entry["task"])
    if defaults is None:
        return None
    repo_id, default_subset, default_split = defaults
    return (
        repo_id,
        entry.get("subset", default_subset),
        entry.get("split", default_split),
    )


def _slice_interval(entry):
    return entry.get("start", 0), entry.get("stop")


def _intervals_overlap(left, right):
    left_start, left_stop = left
    right_start, right_stop = right
    if left_stop is not None and left_stop <= left_start:
        return False
    if right_stop is not None and right_stop <= right_start:
        return False
    return (right_stop is None or left_start < right_stop) and (
        left_stop is None or right_start < left_stop
    )


def validate_hub_train_val_disjoint(config, source="<config>"):
    """Reject overlapping train/validation row ranges from one Hub view.

    Slice steps are deliberately ignored here: the full half-open
    ``[start, stop)`` coverage is compared so sparse or interleaved slices
    cannot silently become a train/validation leakage footgun.
    """
    for train_index, train_entry in enumerate(config["train"]):
        train_view = _hub_view_identity(train_entry)
        if train_view is None:
            continue
        train_interval = _slice_interval(train_entry)
        for val_index, val_entry in enumerate(config["val"]):
            if _hub_view_identity(val_entry) != train_view:
                continue
            val_interval = _slice_interval(val_entry)
            if not _intervals_overlap(train_interval, val_interval):
                continue
            repo_id, subset, split = train_view
            raise ValueError(
                f"{source}: train[{train_index}] and val[{val_index}] overlap "
                f"the same Hub dataset view {repo_id}/{subset}/{split}: "
                f"{train_interval!r} vs {val_interval!r}; use a held-out split "
                "or explicitly disjoint [start, stop) slices"
            )


def normalize_settings(config, source="<config>"):
    settings = {}
    for key in ("train_epoch_size", "val_epoch_size", "seed"):
        value = config.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{source}: {key} must be a positive integer")
        settings[key] = value
    token_estimate_samples = config.get("token_estimate_samples")
    if token_estimate_samples is not None:
        if (
            isinstance(token_estimate_samples, bool)
            or not isinstance(token_estimate_samples, int)
            or token_estimate_samples < 1
        ):
            raise ValueError(f"{source}: token_estimate_samples must be a positive integer")
        settings["token_estimate_samples"] = token_estimate_samples
    for split in ("train", "val"):
        key = f"{split}_weight_unit"
        value = config.get(key)
        if value is None:
            continue
        if value not in WEIGHT_UNITS:
            raise ValueError(f"{source}: {key} must be one of {sorted(WEIGHT_UNITS)}")
        settings[key] = value
    return settings


def normalize_entry(entry, source="<entry>", *, mixture_split="train"):
    if not isinstance(entry, dict):
        raise ValueError(f"{source}: mixture entry must be an object")
    if "task" in entry and "type" in entry and entry["task"] != entry["type"]:
        raise ValueError(
            f"{source}: task and type conflict: {entry['task']!r} != {entry['type']!r}"
        )
    task_name = entry.get("task", entry.get("type"))
    if task_name not in TASK_NAMES:
        raise ValueError(f"{source}: task must be one of {sorted(TASK_NAMES)}, got {task_name!r}")
    unknown = sorted(set(entry) - COMMON_ENTRY_KEYS - TASK_ENTRY_KEYS[task_name])
    if unknown:
        raise ValueError(f"{source}: unknown field(s) for {task_name}: {', '.join(unknown)}")
    repeat = entry.get("repeat", 1)
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"{source}: repeat must be a positive integer")
    normalized = {"task": task_name, "repeat": repeat}
    if mixture_split == "val" and task_name in {"smoltalk", "mmlu"} and "split" not in entry:
        raise ValueError(f"{source}: validation hub entry requires an explicit split")
    if (
        task_name == "local_sft"
        and entry.get("text_profile", DEFAULT_SFT_TEXT_PROFILE) not in TEXT_PROFILES
    ):
        raise ValueError(f"{source}: text_profile must be one of {TEXT_PROFILES}")
    if "weight" in entry:
        raw_weight = entry["weight"]
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"{source}: weight must be a number")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{source}: weight must be positive and finite")
        normalized["weight"] = weight
    for key, value in entry.items():
        if key in {"task", "type", "repeat", "weight"}:
            continue
        normalized[key] = value
    for key in SLICE_KEYS:
        if key not in normalized or normalized[key] is None:
            continue
        value = normalized[key]
        minimum = 1 if key == "step" else 0
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{source}: {key} must be an integer >= {minimum}")
    return normalized


def slice_kwargs(entry):
    return {key: entry[key] for key in SLICE_KEYS if key in entry and entry[key] is not None}


def describe_entry(entry):
    details = []
    for key in (
        "split",
        "subset",
        "render_mode",
        "path",
        "format",
        "text_profile",
        "weight",
        "start",
        "stop",
        "step",
    ):
        if key in entry:
            details.append(f"{key}={entry[key]}")
    detail = ", ".join(details)
    return f"{entry['task']} x{entry['repeat']}" + (f" ({detail})" if detail else "")


def _checked_weight_sum(weights, label):
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError(f"{label} must be positive and finite")
    total = sum(weights)
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{label} sum must be positive and finite; rescale the weights")
    return total


def _sampling_distribution(weights):
    total = _checked_weight_sum(weights, "sampling weights")
    cumulative = []
    running = 0.0
    for weight in weights:
        next_boundary = running + weight
        if not math.isfinite(next_boundary) or next_boundary <= running:
            raise ValueError("sampling weights do not give every source a distinct finite sampling interval")
        cumulative.append(next_boundary)
        running = next_boundary
    if len(cumulative) > 1 and total <= cumulative[-2]:
        raise ValueError("sampling weights do not give the final source a non-empty sampling interval")
    # Random.random draws on a 53-bit lattice. Strictly increasing floats
    # can still leave a source without any draw after multiplication rounds.
    lattice_size = 1 << 53
    ticks = range(lattice_size)

    def draw(tick):
        return (tick / lattice_size) * total

    previous_tick = 0
    for boundary in cumulative[:-1]:
        next_tick = bisect_left(ticks, boundary, lo=previous_tick, key=draw)
        if next_tick == previous_tick or next_tick == lattice_size:
            raise ValueError("sampling weights produce an unreachable source; rescale the weights")
        previous_tick = next_tick
    return total, cumulative


class WeightedTaskMixture:
    """
    Deterministic weighted sampling over task objects.

    Each integer index maps to one sampled task/example using a seed. Sampling is
    with replacement, which is what weighted data mixtures usually want. The
    virtual epoch size controls how many conversations one pass over the dataset
    represents.
    """

    def __init__(self, tasks, weights, epoch_size=None, seed=42):
        if not tasks:
            raise ValueError("WeightedTaskMixture requires at least one task")
        if len(tasks) != len(weights):
            raise ValueError("tasks and weights must have the same length")
        self.tasks = tasks
        self.weights = [float(weight) for weight in weights]
        self.total_weight, self.cumulative = _sampling_distribution(self.weights)
        self.lengths = [len(task) for task in tasks]
        if any(length <= 0 for length in self.lengths):
            raise ValueError("all weighted tasks must be non-empty")
        self.epoch_size = int(epoch_size or sum(self.lengths))
        if self.epoch_size < 1:
            raise ValueError("epoch_size must be >= 1")
        self.seed = int(seed)
        self.mixture_report: dict[str, object] | None = None

    def __len__(self):
        return self.epoch_size

    def num_examples(self):
        return self.epoch_size

    def __getitem__(self, index):
        return self.example_with_source(index)[0]

    def example_with_source(self, index):
        if not isinstance(index, int):
            raise TypeError(f"Index must be an integer, got {type(index)}")
        if index < 0 or index >= self.epoch_size:
            raise IndexError(index)
        rng = random.Random(self.seed + index)
        draw = rng.random() * self.total_weight
        task_idx = 0
        while task_idx < len(self.cumulative) - 1 and draw >= self.cumulative[task_idx]:
            task_idx += 1
        local_idx = rng.randrange(self.lengths[task_idx])
        return self.tasks[task_idx][local_idx], task_idx


def build_task(entry, default_local_format="auto"):
    task_name = entry["task"]
    kwargs = slice_kwargs(entry)
    if task_name == "smoltalk":
        from tasks.smoltalk import SmolTalk

        return SmolTalk(split=entry.get("split", "train"), **kwargs)
    if task_name == "mmlu":
        from tasks.mmlu import MMLU

        return MMLU(
            subset=entry.get("subset", "all"), split=entry.get("split", "auxiliary_train"), **kwargs
        )
    if task_name == "local_sft":
        from tasks.local_sft import LocalSFT

        path = entry.get("path")
        if not path:
            raise ValueError("local_sft entry requires path")
        fmt = entry.get("format", default_local_format)
        return LocalSFT(
            path,
            fmt=fmt,
            text_profile=entry.get("text_profile", DEFAULT_SFT_TEXT_PROFILE),
            **kwargs,
        )
    raise AssertionError(f"unreachable task name: {task_name}")


def build_tasks(config, split, default_local_format="auto"):
    tasks = []
    for entry in config[split]:
        task = build_task(entry, default_local_format=default_local_format)
        tasks.extend([task for _ in range(entry["repeat"])])
    return tasks


def split_uses_weights(config, split):
    weight_unit = config.get("settings", {}).get(f"{split}_weight_unit", "examples")
    return weight_unit == "effective_tokens" or any("weight" in entry for entry in config[split])


def estimate_mean_effective_tokens(task, counter, max_samples, seed):
    """Estimate supervised target tokens per example for one task.

    ``counter`` must use the exact tokenizer/rendering mask that training uses.
    Sampling is deterministic so the resolved mixture plan is reproducible and
    can safely be stored in checkpoint metadata.
    """
    length = len(task)
    if length <= 0:
        raise ValueError("cannot estimate effective tokens for an empty task")
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    sample_count = min(length, max_samples)
    if sample_count == length:
        indices = range(length)
    else:
        indices = random.Random(seed).sample(range(length), sample_count)
    counts = []
    for index in indices:
        count = counter(task[index])
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float))
            or not math.isfinite(count)
            or count <= 0
        ):
            raise ValueError(
                "effective-token counter must return a positive finite number; "
                f"task index {index} returned {count!r}"
            )
        counts.append(float(count))
    return {
        "mean": _checked_weight_sum(counts, "effective token counts") / len(counts),
        "min": min(counts),
        "max": max(counts),
        "sample_count": len(counts),
        "task_size": length,
    }


def resolve_weighted_mixture_plan(
    entries,
    tasks,
    *,
    weight_unit,
    effective_token_counter=None,
    token_estimate_samples=1024,
    seed=42,
):
    """Resolve entry weights into sampling weights and an auditable plan.

    In ``effective_tokens`` mode, entry weights are desired fractions of
    supervised assistant tokens. If source ``i`` has mean effective length
    ``t_i``, its example-sampling weight is ``target_weight_i / t_i``.
    """
    if weight_unit not in WEIGHT_UNITS:
        raise ValueError(f"weight_unit must be one of {sorted(WEIGHT_UNITS)}")
    if len(entries) != len(tasks) or not entries:
        raise ValueError("entries and tasks must have the same non-zero length")
    target_weights = [float(entry.get("weight", entry["repeat"])) for entry in entries]
    target_total = _checked_weight_sum(target_weights, "target mixture weights")
    estimates = None
    if weight_unit == "effective_tokens":
        if effective_token_counter is None:
            raise ValueError("effective_tokens weighting requires an effective_token_counter")
        estimates = [
            estimate_mean_effective_tokens(
                task,
                effective_token_counter,
                token_estimate_samples,
                seed + index * 1_000_003,
            )
            for index, task in enumerate(tasks)
        ]
        sampling_weights = [
            target_weight / estimate["mean"]
            for target_weight, estimate in zip(target_weights, estimates, strict=False)
        ]
    else:
        sampling_weights = list(target_weights)

    sampling_total, _ = _sampling_distribution(sampling_weights)
    expected_token_masses = None
    expected_token_total = None
    if estimates is not None:
        expected_token_masses = [
            sampling_weight * estimate["mean"]
            for sampling_weight, estimate in zip(sampling_weights, estimates, strict=False)
        ]
        expected_token_total = _checked_weight_sum(expected_token_masses, "expected effective token masses")
    sources = []
    for index, (entry, target_weight, sampling_weight) in enumerate(
        zip(entries, target_weights, sampling_weights, strict=False)
    ):
        estimate = None if estimates is None else estimates[index]
        sources.append(
            {
                "source": describe_entry(entry),
                "target_weight": target_weight,
                "target_fraction": target_weight / target_total,
                "sampling_weight": sampling_weight,
                "expected_sample_fraction": sampling_weight / sampling_total,
                "effective_token_estimate": estimate,
                "expected_effective_token_fraction": (
                    None
                    if expected_token_masses is None
                    else expected_token_masses[index] / expected_token_total
                ),
            }
        )
    return sampling_weights, {
        "weight_unit": weight_unit,
        "token_estimate_samples": token_estimate_samples if estimates is not None else None,
        "sources": sources,
    }


def build_dataset(
    config,
    split,
    default_local_format="auto",
    *,
    effective_token_counter=None,
    weight_unit_override=None,
    token_estimate_samples_override=None,
):
    settings = config.get("settings", {})
    has_explicit_token_estimate = (
        "token_estimate_samples" in settings or token_estimate_samples_override is not None
    )
    if weight_unit_override is None:
        any_effective_token_split = any(
            settings.get(f"{name}_weight_unit") == "effective_tokens" for name in ("train", "val")
        )
    else:
        # A CLI override applies to both train and validation builds.
        any_effective_token_split = weight_unit_override == "effective_tokens"
    if has_explicit_token_estimate and not any_effective_token_split:
        raise ValueError(
            "token_estimate_samples requires effective_tokens weighting via the "
            "mixture config or --mixture-weight-unit"
        )
    explicit_sampling_settings = any(
        key in settings for key in ("seed", f"{split}_epoch_size", f"{split}_weight_unit")
    )
    if (
        weight_unit_override is not None
        or split_uses_weights(config, split)
        or explicit_sampling_settings
    ):
        tasks = [
            build_task(entry, default_local_format=default_local_format) for entry in config[split]
        ]
        weight_unit = weight_unit_override or settings.get(f"{split}_weight_unit", "examples")
        token_estimate_samples = (
            token_estimate_samples_override
            if token_estimate_samples_override is not None
            else settings.get("token_estimate_samples", 1024)
        )
        weights, report = resolve_weighted_mixture_plan(
            config[split],
            tasks,
            weight_unit=weight_unit,
            effective_token_counter=effective_token_counter,
            token_estimate_samples=token_estimate_samples,
            seed=settings.get("seed", 42) + (0 if split == "train" else 1_000_000),
        )
        epoch_size = settings.get(f"{split}_epoch_size")
        seed = settings.get("seed", 42) + (0 if split == "train" else 1_000_000)
        dataset = WeightedTaskMixture(tasks, weights, epoch_size=epoch_size, seed=seed)
        report.update({"split": split, "epoch_size": len(dataset), "seed": seed})
        dataset.mixture_report = report
        return dataset
    from tasks.common import TaskMixture

    return TaskMixture(build_tasks(config, split, default_local_format=default_local_format))


def summarize_config(config):
    return {
        split: [describe_entry(entry) for entry in entries]
        for split, entries in config.items()
        if split in {"train", "val"}
    }
