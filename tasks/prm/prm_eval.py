"""Validation metrics for the PRM training loop."""

import math
from itertools import groupby

import torch

from nanochat.post_training.process_reward import build_process_step_batch, process_step_loss


def _average_precision(observations, *, positive_count):
    seen = found = 0
    average_precision = 0.0
    ordered = sorted(observations, key=lambda item: item[0], reverse=True)
    for _, group in groupby(ordered, key=lambda item: item[0]):
        labels = [label for _, label in group]
        gain = sum(label >= 0.5 for label in labels)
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
    negatives = size - positives
    if 0 < positives < size:
        average_precision = _average_precision(observations, positive_count=positives)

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
            "precision": true_positive / predicted_positive if predicted_positive else None,
            "recall": true_positive / positives if positives else None,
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
    model.eval()
    total = min(len(dataset), max_examples if max_examples > 0 else len(dataset))
    losses = []
    accuracies = []
    positives = []
    probability_batches = []
    label_batches = []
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
        cursor += len(examples)
    denom = max(total, 1)
    model.train()
    return {
        "loss": sum(losses) / denom,
        "accuracy": sum(accuracies) / denom,
        "positive_rate": sum(positives) / denom,
        "examples": total,
        **process_reward_metrics(
            torch.cat(probability_batches).reshape(-1).tolist() if probability_batches else [],
            torch.cat(label_batches).reshape(-1).tolist() if label_batches else [],
        ),
    }
