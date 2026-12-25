"""Offline, one bounded excess-loss update on aligned teacher-forced targets."""
import math
from collections import Counter

import torch

from nanochat.chat_protocol import render_supervised_conversation
from nanochat.local_recipe import build


def bounded_weights(prior, excess, quality, *, low=.1, high=.9, rate=1.):
    if prior.keys() != excess.keys() or prior.keys() != quality.keys():
        raise ValueError("missing domain observations or quality gate")
    if any(type(ok) is not bool for ok in quality.values()):
        raise ValueError("need explicit domain quality decisions")
    valid = [k for k in prior if quality[k]]
    if not valid or not 0 <= low <= high <= 1 or not len(valid)*low <= 1 <= len(valid)*high:
        raise ValueError("infeasible quality or weight bounds")
    if not math.isfinite(rate) or rate < 0 or any(
            not math.isfinite(v) or v <= 0 for v in prior.values()) or any(
            not math.isfinite(v) or v < 0 for v in excess.values()):
        raise ValueError("invalid excess or prior")
    logits = {k: math.log(prior[k])+rate*excess[k] for k in valid}
    if not all(math.isfinite(x) for x in logits.values()):
        raise ValueError("nonfinite log weights")
    peak = max(logits.values())
    mass = {k: math.exp(max(-500., v-peak)) for k, v in logits.items()}

    def clipped(k, scale):
        return min(high, max(low, mass[k]*scale))

    a, b = 0., 1./min(mass.values())
    for _ in range(1000):
        mid = (a+b)/2
        if mid in (a, b):
            break
        if sum(clipped(k, mid) for k in valid) < 1:
            a = mid
        else:
            b = mid
    return {k: clipped(k, b) if quality[k] else 0. for k in prior}


@torch.inference_mode()
def compare(reference, proxy, rows, tokenizer):
    sums, counts = Counter(), Counter()
    for row in rows:
        ids, mask, _ = render_supervised_conversation(tokenizer, row)
        losses = []
        for model in (reference, proxy):
            if model.training or model.config.vocab_size != tokenizer.get_vocab_size():
                raise ValueError("aligned evaluation models required")
            tokens = torch.tensor([ids], device=model.get_device())
            keep = torch.tensor(mask[1:], device=tokens.device, dtype=torch.bool)
            loss = model(tokens[:, :-1], tokens[:, 1:], loss_reduction="none")
            supervised = loss.flatten()[keep].double().cpu()
            # A positive-part difference would hide an infinite reference loss.
            if not torch.isfinite(supervised).all() or (supervised < 0).any():
                raise ValueError(f"invalid supervised loss in domain {row['domain']}")
            losses.append(supervised)
        if not losses[0].numel():
            raise ValueError("empty comparison")
        domain = row["domain"]
        sums[domain] += (losses[1]-losses[0]).clamp_min(0).sum().item()
        counts[domain] += losses[0].numel()
    return {k: sums[k]/counts[k] for k in sums}


def freeze_next(spec, reference, proxy, tokenizer, capacity, quality, **bounds):
    if spec["field"] != "domain":
        raise ValueError("need domain mixture")
    _, rows, _ = build(spec, tokenizer, capacity)
    excess = compare(reference, proxy, rows, tokenizer)
    weights = bounded_weights(spec["weights"], excess, quality, **bounds)
    # The same quality decision, scores and caps travel with the next index.
    plan, selected, _ = build(dict(spec, weights=weights, excess=excess, quality=quality), tokenizer, capacity)
    return plan, selected
