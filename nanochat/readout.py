"""Pool selected spans of independent, right-padded causal GPT inputs."""

from itertools import islice

import torch

from nanochat.stage_prefetch import Matrix, batches


def _plans(samples, batch_size, limit):
    samples = iter(samples)
    while group := list(islice(samples, batch_size)):
        width = max(len(ids) for ids, _, _, _ in group)
        if width > limit:
            raise ValueError("Readout context too long")
        rows, spans = [], []
        for ids, start, end, label in group:
            if not 0 <= start < end <= len(ids):
                raise ValueError("Expected a nonempty readout span")
            rows.append(ids if len(ids) == width else ids + [0] * (width - len(ids)))
            spans.append((start, end, label))
        yield spans, Matrix(rows)


@torch.no_grad()
def pooled_features(model, samples, *, batch_size=1, pooling="mean"):
    """Return CPU FP32 vectors and metadata in input order. End indices are exclusive."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive integer feature batch size")
    if pooling not in ("mean", "last"):
        raise ValueError("Unknown readout pooling")
    if batch_size > 1 and model.training:
        raise ValueError("Batched readout requires an evaluation model")
    device = next(model.parameters()).device
    plans = _plans(samples, batch_size, model.config.sequence_len)
    chunks, labels = [], []
    for spans, ids in batches(plans, device):
        hidden = model(ids, logits_mode="hidden")
        # Slice before reducing. Padding, prompts and stop markers never enter
        # the mean, even if an unscored position contains a nonfinite value.
        if pooling == "mean":
            vectors = [hidden[i, start:end].float().mean(0) for i, (start, end, _) in enumerate(spans)]
        else:
            vectors = [hidden[i, end - 1].float() for i, (_, end, _) in enumerate(spans)]
        labels.extend(label for _, _, label in spans)
        # A mean already owns its storage. Avoid launching a stack kernel on
        # the single-sequence default. For last-token views, copy out of the
        # sequence so a CPU result cannot retain the whole hidden tensor.
        if pooling == "mean" and len(vectors) == 1:
            chunks.append(vectors[0].unsqueeze(0).cpu())
        else:
            chunks.append(torch.stack(vectors).cpu())
        del hidden, vectors
    if not chunks:
        raise ValueError("Expected at least one readout sample")
    result = torch.cat(chunks)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite readout features")
    return result, labels
