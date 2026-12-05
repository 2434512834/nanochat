"""Validation metrics for the PRM training loop."""

import math
from itertools import groupby

import torch

from nanochat.post_training.process_reward import build_process_step_batch, process_step_loss


def _average_precision(observations, *, positive_count, error_class=False):
    seen = found = 0
    average_precision = 0.0
    ordered = sorted(observations, key=lambda item: item[0], reverse=not error_class)
    for _, group in groupby(ordered, key=lambda item: item[0]):
        labels = [label for _, label in group]
        gain = sum((label < 0.5) if error_class else (label >= 0.5) for label in labels)
        found += gain
        seen += len(labels)
        average_precision += (gain / positive_count) * (found / seen)
    return average_precision


def process_reward_metrics(probabilities, labels, *, bins=10, threshold=0.5):
    """Compute step-level calibration and ranking metrics across all batches.

    ECE uses equal-width bins; probability 1 belongs to the final bin. PR-AUC
    uses the average-precision convention, with ties entering at one threshold.
    Soft targets are retained for calibration and thresholded at 0.5 for ranking.
    """
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite probability")
    observations = list(zip(probabilities, labels, strict=True))
    for probability, label in observations:
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("probabilities must be finite and in [0, 1]")
        if not math.isfinite(label) or not 0 <= label <= 1:
            raise ValueError("labels must be finite and in [0, 1]")

    size = len(observations)
    counts = [0] * bins
    predicted = [0.0] * bins
    observed = [0] * bins
    true_positive = predicted_positive = positives = 0
    squared_error = 0.0
    for p, label in observations:
        index = min(int(p * bins), bins - 1)
        counts[index] += 1
        predicted[index] += p
        observed[index] += label
        squared_error += (p - label) ** 2
        positives += label >= 0.5
        if p >= threshold:
            predicted_positive += 1
            true_positive += label >= 0.5

    average_precision = None
    error_average_precision = None
    negatives = size - positives
    if 0 < positives < size:
        average_precision = _average_precision(observations, positive_count=positives)
        error_average_precision = _average_precision(
            observations, positive_count=negatives, error_class=True
        )
    true_negative = negatives - (predicted_positive - true_positive)

    return {
        "steps": size,
        "calibration": {
            "brier_score": squared_error / size if size else None,
            "ece": sum(abs(p - y) for p, y in zip(predicted, observed, strict=True)) / size
            if size
            else None,
            "bins": bins,
        },
        "ranking": {
            "average_precision": average_precision,
            "error_average_precision": error_average_precision,
            "precision": true_positive / predicted_positive if predicted_positive else None,
            "recall": true_positive / positives if positives else None,
            "error_recall": true_negative / negatives if negatives else None,
            "positives": positives,
            "negatives": negatives,
            "threshold": threshold,
        },
    }


@torch.no_grad()
def evaluate_process_reward_model(
    model,
    tokenizer,
    dataset,
    *,
    max_seq_len,
    examples_per_step,
    max_examples,
    allow_response_truncation,
    device,
    pinned_host_transfer=False,
):
    total = min(len(dataset), max_examples if max_examples > 0 else len(dataset))
    if not total:
        raise ValueError("PRM validation dataset must contain supervised steps")
    model.eval()
    losses = []
    accuracies = []
    positives = []
    probability_batches = []
    label_batches = []
    audit_results = {}
    first_error = {}
    cursor = 0
    while cursor < total:
        examples = dataset[cursor : min(total, cursor + examples_per_step)]
        batch = build_process_step_batch(
            tokenizer,
            examples,
            max_seq_len=max_seq_len,
            device=device,
            allow_response_truncation=allow_response_truncation,
            pinned_host_transfer=pinned_host_transfer,
        )
        result = process_step_loss(model, batch)
        if not bool(torch.isfinite(result.loss.detach()).item()):
            raise FloatingPointError("non-finite PRM validation loss")
        losses.append(float(result.loss.item()) * len(examples))
        accuracies.append(float(result.accuracy.mean().item()) * len(examples))
        positives.append(float(batch.labels.mean().item()) * len(examples))
        probability_batches.append(result.probabilities.detach().float().cpu())
        label_batches.append(batch.labels.detach().cpu())
        for example, probability, correct in zip(
            examples,
            probability_batches[-1].tolist(),
            result.accuracy.tolist(),
            strict=True,
        ):
            audit_label = example.get("audit_label")
            if audit_label is not None:
                summary = audit_results.setdefault(audit_label, {"count": 0, "correct": 0})
                summary["count"] += 1
                summary["correct"] += int(correct)
                trajectory = example.get("trajectory")
                if trajectory is not None:
                    expected, predicted, unverifiable = first_error.get(
                        trajectory, (None, None, False)
                    )
                    if expected is None and audit_label == "introduces_error":
                        expected = example["id"]
                        unverifiable = example.get("has_prior_unverifiable_step", False)
                    if predicted is None and probability < 0.5:
                        predicted = example["id"]
                    first_error[trajectory] = (expected, predicted, unverifiable)
        cursor += len(examples)
    denom = max(total, 1)
    # Coverage is measured among evaluated trajectories with a labeled error.
    labeled_errors = [
        (expected, predicted, unverifiable)
        for expected, predicted, unverifiable in first_error.values()
        if expected is not None
    ]
    unverifiable_trajectories = sum(unverifiable for _, _, unverifiable in labeled_errors)
    localizable = len(labeled_errors) - unverifiable_trajectories
    exact_matches = sum(
        expected == predicted and not unverifiable
        for expected, predicted, unverifiable in labeled_errors
    )
    model.train()
    return {
        "loss": sum(losses) / denom,
        "accuracy": sum(accuracies) / denom,
        "positive_rate": sum(positives) / denom,
        "examples": total,
        "audit_labels": audit_results,
        "first_error": {
            "trajectories_with_labeled_error": len(labeled_errors),
            "exact_matches": exact_matches,
        },
        "first_error_localization_coverage": (
            localizable / len(labeled_errors) if labeled_errors else None
        ),
        "first_error_unverifiable_trajectories": unverifiable_trajectories,
        "first_error_exact_match_rate": exact_matches / localizable if localizable else None,
        **process_reward_metrics(
            torch.cat(probability_batches).reshape(-1).tolist() if probability_batches else [],
            torch.cat(label_batches).reshape(-1).tolist() if label_batches else [],
        ),
    }
