"""Read-only conditional likelihoods for explicit, complete continuations."""
import math

import torch
import torch.nn.functional as F

from nanochat.context_policy import resolve_context_policy
from nanochat.generation_config import validate_prompt_tokens


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _cache(model, batch_size, capacity):
    from nanochat.engine import KVCache
    c = model.config
    return KVCache(batch_size, c.n_kv_head, capacity, c.attention_head_dim, c.n_layer,
                   model.get_device(), model.compute_dtype, **model.kv_cache_options())


def _branch_states(model, base, start, ids):
    cache = _cache(model, len(ids), start + ids.size(1))
    cache.prefill(base)
    return model(ids, kv_cache=cache, logits_mode="hidden")


def _token_losses(model, states, targets, chunk):
    # Bound the temporary vocabulary matrix even for multi-paragraph options.
    return torch.cat([
        F.cross_entropy(model._project_logits(h).float(), y, reduction="none")
        for h, y in zip(states.split(chunk), targets.split(chunk), strict=True)
    ])


def _shared_answer_scores(model, prompt, groups, batch_size, chunk):
    """Score a common path and its next-token distribution once per request."""
    entries = [entry for group in groups.values() for entry in group]
    answers = [a for _, _, a in entries]
    # Reserve one target even when the shortest answer is a prefix of all
    # the others. Its final token must not consume an extra context position.
    common = 0
    limit = min(map(len, answers)) - 1
    while common < limit and all(a[common] == answers[0][common] for a in answers):
        common += 1
    device = model.get_device()
    ids = torch.tensor([prompt + answers[0][:common]], device=device)
    start = ids.size(1)
    base = _cache(model, 1, start) if any(len(a) > common + 1 for a in answers) else None
    states = model(ids, kv_cache=base, logits_mode="hidden")[0]
    shared_loss = 0.
    if common:
        shared_loss = _token_losses(model, states[len(prompt)-1:-1], ids[0, len(prompt):], chunk).sum()
    # All branches use the same full-vocabulary denominator, including
    # alternatives with identical first tokens or no remaining suffix.
    next_ids = torch.tensor([a[common] for a in answers], device=device)
    logp = F.log_softmax(model._project_logits(states[-1:]).float(), dim=-1)
    totals = shared_loss - logp[0].index_select(0, next_ids)
    del states, logp

    pos = 0
    for group in groups.values():
        if len(group[0][2]) == common + 1:
            pos += len(group)
            continue
        for offset in range(0, len(group), batch_size):
            batch = group[offset:offset+batch_size]
            # The branch token is an input only for answers that continue.
            tail = torch.tensor([a[common:] for _, _, a in batch], device=device)
            states = _branch_states(model, base, start, tail[:, :-1].contiguous())
            loss = _token_losses(model, states.flatten(0, 1), tail[:, 1:].reshape(-1), chunk)
            totals[pos:pos+len(batch)].add_(loss.view(len(batch), -1).sum(dim=1))
            del states, loss
            pos += len(batch)
    scores = [None] * len(entries)
    for (idx, _, _), total in zip(entries, totals.tolist(), strict=True):
        scores[idx] = _number(-total, "log probability")
    return scores


@torch.inference_mode()
def score_pairs(model, pairs, *, batch_size=1, projection_chunk=128, policy=None,
                reuse_prefix=False, share_answer_prefix=False):
    """For each (prefix, continuation) return log p(continuation | prefix).

    Work on fresh causal sequences. Bucket by input length to avoid padding
    or mixing documents. Project just the positions predicting answer tokens.
    Callers supply the terminator if it is part of the event being scored.
    share_answer_prefix includes prompt reuse and requires identical prompts.
    Sharing changes matrix shapes and reduction order, so near ties can move.
    """
    if type(reuse_prefix) is not bool or type(share_answer_prefix) is not bool:
        raise ValueError("reuse_prefix and share_answer_prefix must be boolean")
    if model.training:
        raise ValueError("Scoring requires model.eval()")
    if any(type(n) is not int or n < 1 for n in (batch_size, projection_chunk)):
        raise ValueError("Batch and projection sizes must be positive integers")
    policy = policy or getattr(model, "context_policy", None) or resolve_context_policy(model.config)
    vocab = model.config.vocab_size
    groups = {}
    count = 0
    shared = None
    for prefix, answer in pairs:
        prefix, answer = tuple(prefix), tuple(answer)
        if reuse_prefix or share_answer_prefix:
            if shared is not None and prefix != shared:
                raise ValueError("Prefix reuse requires identical prompts")
            shared = prefix
        validate_prompt_tokens(prefix, vocab)
        validate_prompt_tokens(answer, vocab)
        policy.check_request(len(prefix), len(answer), model=model)
        length = len(prefix)+len(answer)-1
        groups.setdefault(length, []).append((count, prefix, answer))
        count += 1
    if share_answer_prefix and count > 1:
        return _shared_answer_scores(model, shared, groups, batch_size, projection_chunk)
    device = model.get_device()
    scores = [None] * count
    base = None
    start = 0
    if shared and len(shared) > 1 and count > 1:
        # Replay the last prompt token per candidate to predict its first token.
        # Only the immutable, request-local cache is shared across buckets.
        start = len(shared) - 1
        base = _cache(model, 1, start)
        model(torch.tensor([shared[:-1]], device=device), kv_cache=base, logits_mode="none")
    for group in groups.values():
        for offset in range(0, len(group), batch_size):
            batch = group[offset:offset+batch_size]
            ids = torch.tensor([p[start:] + a[:-1] for _, p, a in batch], device=device)
            targets = torch.tensor([t for _, _, a in batch for t in a], device=device)
            if base is None:
                states = model(ids, logits_mode="hidden")
            else:
                states = _branch_states(model, base, start, ids)
            if len(batch) == 1 and targets.numel() <= projection_chunk:
                # Match the reference reduction (including its rounding) and avoid
                # copying the entire prefix or allocating a token-loss vector.
                logits = model._project_logits(states[0, -targets.numel():]).float()
                total = F.cross_entropy(logits, targets, reduction="sum").item()
                scores[batch[0][0]] = _number(-total, "log probability")
                del states, logits
                continue
            selected = torch.cat([states[i, -len(a):] for i, (_, _, a) in enumerate(batch)])
            del states
            loss = _token_losses(model, selected, targets, projection_chunk)
            sizes = [len(a) for _, _, a in batch]
            totals = torch.stack([part.sum() for part in loss.split(sizes)]).tolist()
            del selected, loss
            for (idx, _, _), total in zip(batch, totals, strict=True):
                scores[idx] = _number(-total, "log probability")
    return scores


def rank(model, prefix, options, *, check=None, bonus=None, length_power=0.,
         batch_size=1, projection_chunk=128, policy=None, reuse_prefix=False, share_answer_prefix=False):
    """Rank unique token sequences. Hard eligibility precedes scoring and any bonus."""
    if not 0 <= _number(length_power, "length_power") <= 1:
        raise ValueError("length_power must be in [0, 1]")
    prefix = tuple(prefix)
    validate_prompt_tokens(prefix, model.config.vocab_size)
    unique = {}
    for option in options:
        ids = tuple(option)
        validate_prompt_tokens(ids, model.config.vocab_size)
        if ids in unique:
            continue
        allowed = True if check is None else check(prefix, ids)
        if type(allowed) is not bool:
            raise ValueError("Eligibility must be boolean")
        unique[ids] = allowed
    accepted = [ids for ids, allowed in unique.items() if allowed]
    values = score_pairs(model, ((prefix, ids) for ids in accepted), policy=policy,
                         batch_size=batch_size, projection_chunk=projection_chunk,
                         reuse_prefix=reuse_prefix, share_answer_prefix=share_answer_prefix)
    result = []
    for ids, logp in zip(accepted, values, strict=True):
        reward = 0. if bonus is None else _number(bonus(prefix, ids), "bonus")
        score = _number(logp/len(ids)**length_power + reward, "score")
        result.append(dict(ids=ids, logp=logp, bonus=reward, score=score))
    return sorted(result, key=lambda r: r["score"], reverse=True)


def rank_replies(engine, prompt, replies, *, check=None, length_power=0., min_margin=0.,
                 batch_size=1, projection_chunk=128, draft=None, reuse_prefix=False, share_answer_prefix=False):
    """Score supplied answers or keep an explicitly completed, admissible draft.

    A caller that supplies a draft opts into repair-only mode. The margin
    applies only when rescoring. Never supply a truncated model response.
    """
    if not isinstance(prompt, str) or not prompt.strip() or isinstance(replies, str):
        raise ValueError("Expected a prompt and an iterable of candidate strings")
    if _number(min_margin, "min_margin") < 0:
        raise ValueError("min_margin must be nonnegative")
    if draft is not None and not isinstance(draft, str):
        raise ValueError("Expected a completed draft string")
    if engine.model.training or not 0 <= _number(length_power, "length_power") <= 1:
        raise ValueError("Expected eval mode and a length power in [0, 1]")
    if any(type(n) is not int or n < 1 for n in (batch_size, projection_chunk)):
        raise ValueError("Batch and projection sizes must be positive integers")
    if type(reuse_prefix) is not bool or type(share_answer_prefix) is not bool:
        raise ValueError("reuse_prefix and share_answer_prefix must be boolean")
    tokenizer = engine.tokenizer
    prefix = tokenizer.render_next_turn(prompt)
    end = tokenizer.encode_special("<|assistant_end|>")
    lookup = {}
    for text in replies:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected nonempty candidate text")
        ids = tuple(tokenizer.encode(text)) + (end,)
        if len(ids) < 2 or lookup.setdefault(ids, text) != text:
            raise ValueError("Empty or ambiguous tokenization")
    eligible = []
    for ids, text in lookup.items():
        allowed = True if check is None else check(text)
        if type(allowed) is not bool:
            raise ValueError("Eligibility must be boolean")
        if allowed:
            eligible.append(ids)
    if draft is not None:
        for ids in eligible:
            if draft == lookup[ids]:
                validate_prompt_tokens(prefix, engine.model.config.vocab_size)
                validate_prompt_tokens(ids, engine.model.config.vocab_size)
                engine.context_policy.check_request(len(prefix), len(ids), model=engine.model)
                return dict(answer=draft, reason="retained", margin=None, candidates=[],
                            filtered=len(lookup)-len(eligible))
    rows = rank(engine.model, prefix, eligible, policy=engine.context_policy,
                length_power=length_power, batch_size=batch_size, projection_chunk=projection_chunk,
                reuse_prefix=reuse_prefix, share_answer_prefix=share_answer_prefix)
    for row in rows:
        ids = row.pop("ids")
        row.update(answer=lookup[ids], tokens=len(ids))
    gap = rows[0]["score"] - rows[1]["score"] if len(rows) > 1 else None
    reason = "empty" if not rows else "ambiguous" if gap is not None and gap <= min_margin else "selected"
    return dict(answer=rows[0]["answer"] if reason == "selected" else None, reason=reason,
                margin=gap, candidates=rows, filtered=len(lookup)-len(rows))
