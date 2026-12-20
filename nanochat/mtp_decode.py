"""Greedy MTP with target-model KV verification for one request."""
import torch

from nanochat.engine import _sample_next_token


def greedy(model, hidden):
    return _sample_next_token(model._project_logits(hidden[:, -1]), None, 0, None)


def draft_token(model, states, teacher_ids):
    length = states.size(1)
    features = model.mtp_layer(states, model.transformer.wte(teacher_ids).to(states.dtype),
                               torch.zeros_like(teacher_ids), model.cos[:, :length], model.sin[:, :length])
    return greedy(model, features)


def verified_tokens(model, prompt, cache, limit):
    ids = torch.tensor([prompt], device=model.get_device())
    states = model(ids, kv_cache=cache, logits_mode="hidden")
    emitted = 0
    while emitted < limit:
        first = greedy(model, states)
        emitted += 1
        yield first.item()
        if emitted == limit:
            return
        draft = draft_token(model, states, torch.cat((ids[:, 1:], first), 1))
        # Appending a chunk writes only the KV suffix. The recurrent and
        # embedding state must also return to the committed prefix on rejection.
        position = cache.get_pos()
        previous_embedding, previous_token = cache.prev_embedding, cache.prev_token
        recurrent = {k: tuple(v.clone() for v in values) for k, values in cache.hybrid.items()}
        pair = torch.cat((first, draft), 1)
        update = model(pair, kv_cache=cache, logits_mode="hidden")
        correct = greedy(model, update[:, :1])
        emitted += 1
        yield correct.item()
        if emitted == limit:
            return
        if not torch.equal(draft, correct):
            cache.cache_seqlens.fill_(position)
            cache.prev_embedding, cache.prev_token = previous_embedding, previous_token
            cache.hybrid, cache.pending_hybrid = recurrent, {}
            pair = torch.cat((first, correct), 1)
            update = model(pair, kv_cache=cache, logits_mode="hidden")
        ids = torch.cat((ids, pair), 1)
        states = torch.cat((states, update), 1)
