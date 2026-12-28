import torch
import torch.nn.functional as F
from nanochat.stage_objectives import checked_preference_margin, chunked_completion_logps, dpo_loss, paired_logps
from .loss_chunk import recompute


def _supervised_spans(targets):
    """Read shifted host labels once, without a CUDA nonzero or a device-to-host copy."""
    start = None
    for i, label in enumerate(targets):
        if label == -100:
            if start is not None:
                yield slice(start, i)
                start = None
        elif start is None:
            start = i
    if start is not None:
        yield slice(start, len(targets))


def response_spans(x, y, targets):
    if x.shape != (1, len(targets)) or y.shape != x.shape:
        raise ValueError("Preference input and shifted target lengths differ")
    spans = tuple(_supervised_spans(targets))
    if not spans:
        raise ValueError("Preference example has no supervised targets")
    return spans


def compact_response(tensor, spans):
    # Materialize even a single span so a frozen reference slice retained by
    # checkpointing doesn't keep the entire prompt's hidden states alive.
    return torch.cat([tensor[:, part] for part in spans], dim=1)


def batched_preference_loss(model, reference, example, prepared, args, device):
    """Right-pad the causal inputs only. All observed context remains in the trunk."""
    if len(example) != 2 or (prepared is not None and len(prepared) != 2):
        raise ValueError("Expected a chosen and rejected response")
    width = max(len(ids) for ids, _ in example)
    inputs, labels, spans, counts = [], [], [], []
    for i, (ids, targets) in enumerate(example):
        if len(ids) != len(targets):
            raise ValueError("Preference input and shifted target lengths differ")
        parts = list(_supervised_spans(targets))
        if not parts:
            raise ValueError("Preference example has no supervised targets")
        if prepared is None:
            x = torch.tensor([ids], device=device)
            y = torch.tensor([targets], device=device)
        else:
            x, y = prepared[i]
            if x.shape != (1, len(ids)) or y.shape != x.shape:
                raise ValueError("Prefetched preference shapes differ from the host example")
        pad = width - len(ids)
        inputs.append(F.pad(x, (0, pad)) if pad else x)
        spans.extend((i, part) for part in parts)
        labels.extend(y[:, part] for part in parts)
        counts.append(sum(part.stop - part.start for part in parts))
    inputs = torch.cat(inputs)
    labels = torch.cat(labels, dim=1)

    def score(net):
        states = net(inputs, logits_mode="hidden")
        active = torch.cat([states[i:i + 1, part] for i, part in spans], dim=1)
        flat_ce = getattr(args, "flat_completion_ce", False)
        size = getattr(args, "loss_chunk_size", 0)
        if size:
            return chunked_completion_logps(net._project_logits, active, labels, counts, size, flat_ce=flat_ce)
        return paired_logps(net._project_logits(active), labels, counts, flat_ce=flat_ce)

    with torch.no_grad():
        baseline = score(reference) if reference is not None else None
    policy = score(model)
    lengths = None if args.preference == "dpo" else policy.new_tensor(counts)
    return preference_loss(args.preference, policy, baseline, args.beta, lengths, args.simpo_margin)


def encode_feedback(row, tokenizer, limit):
    """KTO trains on one labelled completion. Keep earlier assistant turns masked."""
    from .agent_examples import StageExample
    from .admission import preference_prompt, required_text

    label = row.get("desirable")
    if type(label) is not bool or {"chosen", "rejected", "messages", "agent_metadata"} & row.keys():
        raise ValueError("KTO needs a single response and a boolean desirable label")
    messages = preference_prompt(row["prompt"])
    response = required_text(row.get("response"), "response")
    conversation = {"messages": [*messages, {"role": "assistant", "content": response}]}
    prefix = tokenizer.render_for_completion(conversation)
    tokens, mask = tokenizer.render_conversation(conversation)
    if len(tokens) - 1 > limit or tokens[:len(prefix)] != prefix or not any(mask[len(prefix):]):
        raise ValueError("Invalid or overlong KTO completion")
    labels = [t if i >= len(prefix) and mask[i] else -100 for i, t in enumerate(tokens[1:], 1)]
    return StageExample([(tokens[:-1], labels)], dict(identity=["kto", label], desirable=label))


def _kto_terms(policy, reference, labels):
    logp = F.log_softmax(policy.float(), dim=-1)
    with torch.no_grad():
        logq = F.log_softmax(reference.float(), dim=-1)
        kl = (logp.exp() * (logp - logq)).sum()
    ratio = (logp - logq).gather(-1, labels.unsqueeze(-1)).sum()
    return ratio, kl


def _kto_result(ratio, kl, desirable, beta):
    # Clamp only the complete detached KL, never individual blocks.
    utility = checked_preference_margin(beta * (ratio - kl.clamp_min(0.)))
    loss = torch.sigmoid(-utility if desirable else utility)
    return loss, utility.detach()


def kto_feedback(policy, reference, labels, desirable, beta):
    """Detached sum of conditional KLs along observed reply prefixes, including EOS."""
    active = labels.ne(-100)
    terms = _kto_terms(policy[active], reference[active], labels[active])
    return _kto_result(*terms, desirable, beta)


def chunked_kto_feedback(model, reference, x, y, targets, desirable, beta, size):
    spans = response_spans(x, y, targets)
    labels = compact_response(y, spans).squeeze(0)
    with torch.no_grad():
        fixed = compact_response(reference(x, logits_mode="hidden"), spans).squeeze(0)
    states = compact_response(model(x, logits_mode="hidden"), spans).squeeze(0)

    def evaluate(rows, ref_rows, tokens):
        with torch.no_grad():
            baseline = reference._project_logits(ref_rows)
        return _kto_terms(model._project_logits(rows), baseline, tokens)

    parts = []
    for chunk in zip(states.split(size), fixed.split(size), labels.split(size), strict=True):
        parts.append(recompute(evaluate, *chunk) if torch.is_grad_enabled() else evaluate(*chunk))
    ratios, kls = zip(*parts, strict=True)
    return _kto_result(torch.stack(ratios).sum(), torch.stack(kls).sum(), desirable, beta)


def preference_loss(kind, policy, reference, beta, lengths, margin):
    if kind == "dpo":
        return dpo_loss(policy, reference, beta)
    scores = policy / lengths
    if kind == "orpo":
        # Log odds of the geometric mean response probability. expm1 preserves
        # precision close to one, including a rounded log probability of zero.
        complement = (-torch.expm1(scores)).clamp_min(torch.finfo(scores.dtype).eps)
        odds = scores - complement.log()
        gap = checked_preference_margin(odds[0] - odds[1])
        return -scores[0] - beta * F.logsigmoid(gap), gap.detach()
    if kind == "simpo":
        gap = checked_preference_margin(beta * (scores[0] - scores[1]) - margin)
        return -F.logsigmoid(gap), gap.detach()
    if kind == "ipo":
        scores = scores - reference / lengths
        gap = scores[0] - scores[1]
        return (gap - 0.5 / beta).square(), gap.detach()
    raise ValueError(kind)
