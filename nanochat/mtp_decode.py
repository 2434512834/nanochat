"""Greedy MTP with target-model KV verification for one request."""
import torch
from torch.nn import functional as F

from nanochat.engine import _sample_next_token


def greedy(model, hidden):
    return _sample_next_token(model._project_logits(hidden[:, -1]), None, 0, None)


def draft_features(model, states, teacher_ids):
    length = states.size(1)
    return model.mtp_layer(states, model.transformer.wte(teacher_ids).to(states.dtype),
                           torch.zeros_like(teacher_ids), model.cos[:, :length], model.sin[:, :length])


def draft_token(model, states, teacher_ids):
    return greedy(model, draft_features(model, states, teacher_ids))


def recursive_drafts(model, states, teachers, count):
    drafts = []
    for _ in range(count):
        states = draft_features(model, states, teachers)
        token = greedy(model, states)
        drafts.append(token)
        # Each horizon pairs the same RoPE positions with teachers one token further ahead.
        teachers = torch.cat((teachers[:, 1:], token), dim=1)
    return torch.cat(drafts, dim=1)


class DraftCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.length = 0
        self.key = None
        self.value = None


def cached_draft_token(model, states, teacher_ids, cache):
    layer = model.mtp_layer
    end = cache.length + states.size(1)
    x, q, k, v = layer.project(states, model.transformer.wte(teacher_ids).to(states.dtype),
                               model.cos[:, cache.length:end], model.sin[:, cache.length:end])
    if cache.key is None:
        shape = (k.size(0), k.size(1), cache.capacity, k.size(-1))
        cache.key, cache.value = k.new_empty(shape), v.new_empty(shape)
    cache.key[:, :, cache.length:end] = k
    cache.value[:, :, cache.length:end] = v
    cache.length = end
    # Only the newest draft query is needed, and it sees the whole cached prefix.
    attention = F.scaled_dot_product_attention(q[:, :, -1:, :], cache.key[:, :, :end], cache.value[:, :, :end])
    features = layer.finish(x[:, -1:], attention)
    return greedy(model, features)


def verified_tokens(model, prompt, cache, limit, *, cache_draft=False, draft_tokens=1):
    ids = torch.tensor([prompt], device=model.get_device())
    states = model(ids, kv_cache=cache, logits_mode="hidden")
    draft_cache = DraftCache(len(prompt) + limit - 1) if cache_draft else None
    emitted = 0
    while emitted < limit:
        first = greedy(model, states)
        emitted += 1
        yield first.item()
        if emitted == limit:
            return
        if emitted + 1 == limit:
            # The last output never goes back into the model. A speculative
            # pair here would consume one extra physical KV and RoPE position.
            final = model(first, kv_cache=cache, logits_mode="hidden")
            yield greedy(model, final).item()
            return
        teachers = torch.cat((ids[:, 1:], first), 1)
        count = min(draft_tokens, limit - emitted - 1)
        if cache_draft:
            draft = cached_draft_token(model, states, teachers, draft_cache)
        elif count == 1:
            draft = draft_token(model, states, teachers)
        else:
            draft = recursive_drafts(model, states, teachers, count)
        # Appending a chunk writes only the KV suffix. The recurrent and
        # embedding state must also return to the committed prefix on rejection.
        position = cache.get_pos()
        previous_embedding, previous_token = cache.prev_embedding, cache.prev_token
        recurrent = {k: tuple(v.clone() for v in values) for k, values in cache.hybrid.items()}
        chunk = torch.cat((first, draft), 1)
        update = model(chunk, kv_cache=cache, logits_mode="hidden")
        peak, correct = model._project_logits(update[:, :-1]).float().max(dim=-1)
        # Transfer all verification results together. Only the prefix through
        # the first mismatch is valid with the verified conditioning tokens.
        verified, matches, finite = torch.cat((correct, draft.eq(correct), peak.isfinite()), dim=0).tolist()
        committed = matches.index(0) + 1 if 0 in matches else count
        if not all(finite[:committed]):
            raise ValueError("NaN, positive infinity or fully masked logits in MTP verification")
        yield from verified[:committed]
        emitted += committed
        if not matches[committed - 1]:
            cache.cache_seqlens.fill_(position)
            cache.prev_embedding, cache.prev_token = previous_embedding, previous_token
            cache.hybrid, cache.pending_hybrid = recurrent, {}
            chunk = torch.cat((first, correct[:, :committed]), 1)
            update = model(chunk, kv_cache=cache, logits_mode="hidden")
        if cache_draft:
            ids, states = chunk, update
        else:
            ids = torch.cat((ids, chunk), 1)
            states = torch.cat((states, update), 1)
