"""Pool selected spans of independent, right-padded causal GPT inputs."""

from itertools import islice

import torch

from nanochat.stage_prefetch import Matrix, batches


def require_process_sharing(model):
    """Only dense, causal frozen readouts can reuse a longer sequence's prefix."""
    from nanochat.gpt import GPT

    if not isinstance(model, GPT) or model.training:
        raise ValueError("Process prefix sharing requires a native GPT in evaluation mode")
    config = model.config
    if (config.experts or getattr(model, "expert_parallel", False) or config.attention_variant is not None
            or config.dsa_top_k is not None or config.qsa_budget is not None):
        raise ValueError("Process prefix sharing requires dense attention and FFNs")


def process_runs(samples):
    """Group one answer's successive, independently tokenized cumulative steps.

    Each step ends immediately before its assistant terminator. A tokenizer may
    merge across the new line, in which case the earlier sequence needs its own
    forward. Keep every label and never cross an answer boundary.
    """
    previous = None
    steps = []
    for ids, start, end, label in samples:
        if not 0 < start < end == len(ids) - 1:
            raise ValueError("Invalid cumulative process span")
        if previous is not None:
            prior_ids, prior_start, prior_end = previous
            if start != prior_start or end <= prior_end or ids[:prior_end] != prior_ids[:prior_end]:
                yield (*previous, steps)
                steps = []
        steps.append((end, label))
        previous = ids, start, end
    if previous is not None:
        yield (*previous, steps)


def process_means(hidden, start, end, steps):
    """Exclude prompt, terminal token and padding before each FP32 reduction."""
    if not steps or steps[-1][0] != end or not 0 < start < end < len(hidden):
        raise ValueError("Invalid cumulative process readout")
    body = hidden[start:end].float()
    previous = start
    for stop, label in steps:
        if not previous < stop <= end:
            raise ValueError("Invalid cumulative process boundary")
        yield body[:stop-start].mean(0), label
        previous = stop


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
def pooled_features(model, samples, *, batch_size=1, pooling="mean", stats=None):
    """Return CPU FP32 vectors with labels in input order. Process mode consumes process_runs.

    End indices are exclusive. Optional stats count sequences and forwards separately
    from the number of output vectors, since a sequence may contain several steps.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive integer feature batch size")
    if pooling not in ("mean", "last", "process"):
        raise ValueError("Unknown readout pooling")
    if pooling == "process":
        require_process_sharing(model)
    if batch_size > 1 and model.training:
        raise ValueError("Batched readout requires an evaluation model")
    device = next(model.parameters()).device
    plans = _plans(samples, batch_size, model.config.sequence_len)
    chunks, labels = [], []
    sequences = 0
    for spans, ids in batches(plans, device):
        sequences += len(spans)
        hidden = model(ids, logits_mode="hidden")
        # Slice before reducing. Padding, prompts and stop markers never enter
        # the mean, even if an unscored position contains a nonfinite value.
        if pooling == "process":
            vectors = []
            for i, (start, end, steps) in enumerate(spans):
                for vector, label in process_means(hidden[i], start, end, steps):
                    vectors.append(vector)
                    labels.append(label)
        else:
            if pooling == "mean":
                vectors = [hidden[i, start:end].float().mean(0) for i, (start, end, _) in enumerate(spans)]
            else:
                vectors = [hidden[i, end - 1].float() for i, (_, end, _) in enumerate(spans)]
            labels.extend(label for _, _, label in spans)
        # A mean already owns its storage. Avoid launching a stack kernel on
        # the single-sequence default. For last-token views, copy out of the
        # sequence so a CPU result cannot retain the whole hidden tensor.
        if pooling != "last" and len(vectors) == 1:
            chunks.append(vectors[0].unsqueeze(0).cpu())
        else:
            chunks.append(torch.stack(vectors).cpu())
        del hidden, vectors
    if not chunks:
        raise ValueError("Expected at least one readout sample")
    result = torch.cat(chunks)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite readout features")
    if stats is not None:
        stats.update(sequences=sequences, forwards=len(chunks), features=len(labels))
    return result, labels
