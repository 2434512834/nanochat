"""Token sampling and logit transforms for inference."""

import torch
import torch.nn.functional as F

from nanochat.generation_config import validate_sampling_config, validate_top_p


@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None, *, top_p=1.0):
    """Sample a single next token from given logits of shape (B, vocab_size). Returns (B, 1)."""
    temperature, top_k = validate_sampling_config(temperature, top_k)
    return _sample_next_token(logits, rng, temperature, top_k, top_p=validate_top_p(top_p))


def _sample_next_token(logits, rng, temperature, top_k, *, top_p=1.0, observer=None, rows=None, min_p=0., distribution=None):
    """Sample with settings already checked at the generation boundary."""
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.shape[0] or not logits.shape[1]:
        raise ValueError("logits must be a non-empty floating BxV tensor")
    work = logits.float()
    # A row maximum propagates NaN and +inf, and is -inf only for a fully masked row.
    peak, greedy = work.max(dim=-1, keepdim=True)
    invalid = ~torch.isfinite(peak.squeeze(1))
    if invalid.any():
        rows = invalid.nonzero().flatten().tolist()
        raise ValueError(f"NaN, positive infinity or fully masked logits in rows {rows}")
    if temperature == 0:
        if distribution is not None:
            distribution(torch.zeros_like(work).scatter_(1, greedy, 1.))
        return greedy
    if top_k and top_k < work.size(1):
        # Keep cutoff ties in vocabulary order so sampled indices are token IDs.
        cutoff = work.topk(top_k, dim=-1).values[:, -1:]
        work = work.masked_fill(work < cutoff, -torch.inf)
    # At extreme temperatures even differences beyond FP32 range can
    # carry probability. Halve both operands before subtracting.
    if temperature > 1e35:
        work, peak, temperature = work * 0.5, peak * 0.5, temperature * 0.5
    probs = F.softmax((work - peak) / temperature, dim=-1)
    if min_p:
        probs.masked_fill_(probs < min_p * probs.amax(-1, keepdim=True), 0.)
        probs.div_(probs.sum(-1, keepdim=True))
    if top_p < 1:
        # Smallest prefix reaching the threshold. Stable order breaks exact
        # probability ties by token ID. Restore vocabulary order before sampling.
        ordered, indices = probs.sort(dim=-1, descending=True, stable=True)
        cumulative = ordered.cumsum(dim=-1, dtype=torch.float64)
        discard = cumulative[:, :-1] >= top_p * cumulative[:, -1:]
        ordered[:, 1:].masked_fill_(discard, 0.)
        probs = torch.zeros_like(probs).scatter_(1, indices, ordered)
        probs.div_(probs.sum(dim=-1, keepdim=True))
    if distribution is not None:
        distribution(probs)
    samples = torch.multinomial(probs, num_samples=1, generator=rng)
    if observer is not None:
        observer(tuple(rows), probs.gather(1, samples).squeeze(1).log())
    return samples


def repetition_adjusted_scores(scores, penalty):
    """Transform logits for tokens already present in a sequence."""
    return torch.where(scores < 0, scores * penalty, scores / penalty)
