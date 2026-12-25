import torch
import torch.nn.functional as F
from nanochat.stage_objectives import dpo_loss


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


def kto_feedback(policy, reference, labels, desirable, beta):
    """Detached sum of conditional KLs along observed reply prefixes, including EOS."""
    active = labels.ne(-100)
    logp = F.log_softmax(policy[active].float(), dim=-1)
    with torch.no_grad():
        logq = F.log_softmax(reference[active].float(), dim=-1)
        kl = (logp.exp() * (logp - logq)).sum().clamp_min(0.)
    ratio = (logp - logq).gather(-1, labels[active].unsqueeze(-1)).sum()
    utility = beta * (ratio - kl)
    loss = torch.sigmoid(-utility if desirable else utility)
    return loss, utility.detach()


def preference_loss(kind, policy, reference, beta, lengths, margin):
    if kind == "dpo":
        return dpo_loss(policy, reference, beta)
    scores = policy / lengths
    if kind == "orpo":
        # Log odds of the geometric mean response probability. expm1 preserves
        # precision close to one, including a rounded log probability of zero.
        complement = (-torch.expm1(scores)).clamp_min(torch.finfo(scores.dtype).eps)
        odds = scores - complement.log()
        gap = odds[0] - odds[1]
        return -scores[0] - beta * F.logsigmoid(gap), gap.detach()
    if kind == "simpo":
        gap = beta * (scores[0] - scores[1]) - margin
        return -F.logsigmoid(gap), gap.detach()
    if kind == "ipo":
        scores = scores - reference / lengths
        gap = scores[0] - scores[1]
        return (gap - 0.5 / beta).square(), gap.detach()
    raise ValueError(kind)
