"""Offline learning-effectiveness signals. These are hypotheses, never promotion gates."""
from collections import defaultdict
import math


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Expected a finite observation")
    return x


def _rate(x):
    if not 0 <= _number(x) <= 1:
        raise ValueError("Expected a fraction")
    return x


def diagnose(history, settings):
    gap, delta = _rate(settings["gap"]), _rate(settings["min_change"])
    dominant, minimum = _rate(settings["dominant_share"]), settings["min_inputs"]
    if not gap or not delta or type(minimum) is not int or minimum < 2 or not history:
        raise ValueError("Require positive thresholds and at least one snapshot")
    tasks = defaultdict(list)
    alerts, contracts = [], {}
    last = (-1, -1)
    for snapshot in history:
        phase, step = snapshot["phase"], snapshot["step"]
        order = ("before", "during", "after").index(phase)
        if type(step) is not int or step < 0 or step < last[1] or order < last[0]:
            raise ValueError("Snapshots must follow committed training progress")
        last = order, step
        checkpoint = snapshot["checkpoint_id"]
        if not checkpoint:
            raise ValueError("Missing snapshot checkpoint")
        signals = defaultdict(dict)
        def warn(task, code, **details):
            alerts.append(dict(task=task, phase=phase, step=step, checkpoint_id=checkpoint,
                               signal=code, **details))

        for task, row in snapshot.get("teacher_forcing_by_task", {}).items():
            signals[task]["teacher_forcing"] = {k: _number(row[k]) for k in
                ("content_loss", "eos_loss", "content_accuracy", "eos_accuracy", "sequence_exact_match")
                if row.get(k) is not None}
        for task, count in snapshot.get("supervised_tokens", {}).items():
            if type(count) is not int or count < 0:
                raise ValueError("Invalid effective token count")
            signals[task]["training_targets"] = count
            if phase != "before" and not count:
                warn(task, "no_effective_supervision")
        for report in snapshot.get("evaluations", []):
            split = report["split"]
            if split not in {"train", "dev", "test"} or report["checkpoint_id"] != checkpoint:
                raise ValueError("Mismatched evaluation snapshot")
            for g in report["groups"]:
                task = g["task"]
                name = (task, split, g["slice"], g["metric"])
                contract = (report["protocol"], report["suite_sha256"], report["mode"], g["samples"])
                if contracts.setdefault(name, contract) != contract:
                    raise ValueError(f"Measurement protocol changed: {name}")
                metric = signals[task].setdefault("generation", {}).setdefault(g["metric"], {})
                key = split + "/" + g["slice"]
                if key in metric:
                    raise ValueError("Duplicate task measurement")
                score = g["complete_answer_score"]
                metric[key] = _rate(score) if score is not None else None
                if g["unique_inputs"] >= minimum:
                    if g["unique_answers"] == 1:
                        warn(task, "constant_answer", subset=key)
                    elif _rate(g["dominant_answer_share"]) >= dominant:
                        warn(task, "repeated_answer", subset=key)
        if not signals:
            raise ValueError("No task observations")
        for task, item in signals.items():
            baseline = tasks[task][0] if tasks[task] else {}
            now, old = item.get("teacher_forcing", {}), baseline.get("teacher_forcing", {})
            def changed(key, sign=1):
                return key in now and key in old and (now[key]-old[key])*sign >= delta
            if changed("eos_accuracy") and not changed("content_accuracy") and "content_accuracy" in now.keys() & old.keys():
                warn(task, "eos_only_gain")
            for metric, values in item.get("generation", {}).items():
                score = values.get("dev/standard")
                if score is None:
                    continue
                prior = baseline.get("generation", {}).get(metric, {}).get("dev/standard")
                if prior is not None:
                    if changed("content_loss", -1) and score - prior < delta:
                        warn(task, "loss_down_without_answer_gain", metric=metric)
                    if prior - score >= gap:
                        warn(task, "capability_regression", metric=metric, drop=prior-score)
                train = values.get("train/standard")
                if train is not None and train - score >= gap:
                    warn(task, "train_dev_gap", metric=metric, gap=train-score)
                for subset, other in values.items():
                    if subset.startswith("dev/") and other is not None and score-other >= gap:
                        code = {"dev/unseen_template": "template_dependence",
                                "dev/paraphrase": "paraphrase_gap"}.get(subset, "generalization_gap")
                        warn(task, code, subset=subset, metric=metric, gap=score-other)
            tasks[task].append(dict(item, phase=phase, step=step, checkpoint_id=checkpoint))
        # Compare gains only within one scoring protocol. Never pool numeric, judge and tool scores.
        by_metric = defaultdict(list)
        for task, item in signals.items():
            for metric, values in item.get("generation", {}).items():
                old = tasks[task][0].get("generation", {}).get(metric, {}).get("dev/standard")
                score, count = values.get("dev/standard"), item.get("training_targets")
                if old is not None and score is not None and count is not None:
                    by_metric[metric].append((count, task, score-old))
        for metric, points in by_metric.items():
            points.sort()
            low, high = points[0], points[-1]
            if high[0] > low[0] and high[2] >= delta and low[2] < delta:
                warn(low[1], "gain_concentrated_in_frequent_task", metric=metric, frequent=high[1])
    return dict(version=1, tasks=dict(tasks), signals=alerts, control_allowed=False)
