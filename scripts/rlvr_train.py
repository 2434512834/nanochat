"""On-policy group updates on verified single- and multi-turn tasks."""
import torch

from nanochat.rollout import InvalidReward, sample_group
from nanochat.stage_objectives import completion_logps
from nanochat.training_routes.advantages import group_advantages
from scripts.reward_train import feature


@torch.no_grad()
def learned_score(tok, reference, prefix, text, head, weight):
    # Process labels refer to successive newline-separated answer prefixes.
    lines = text.splitlines() if head["kind"] == "process" else [text]
    if not lines or len(lines) > 32 or any(not line.strip() for line in lines):
        return 0.
    scores = []
    for end in range(1, len(lines)+1):
        body = tok.encode("\n".join(lines[:end]))
        ids = prefix + body + [tok.encode_special("<|assistant_end|>")]
        if not body or len(ids) > reference.config.sequence_len:
            return 0.
        scores.append(feature(reference, ids, len(prefix)) @ weight + head["bias"])
    # A minimum can hide +inf in an intermediate process score. Mark bad
    # logits before reduction and reuse the existing single device readback.
    logits = torch.stack(scores)
    score = logits.masked_fill(~torch.isfinite(logits), torch.nan).min().sigmoid().item()
    if not 0 <= score <= 1:
        raise InvalidReward("Nonfinite learned reward")
    return score


@torch.no_grad()
def rollout(model, tok, example, rng, limit, args, scorer=None, *, evaluate=False, tasks=None):
    samples = sample_group(model, tok, example, rng, limit, args, scorer, evaluate, tasks)
    seqs, rewards = zip(*samples)
    if evaluate:
        return int(rewards[0] >= 1)
    adv = group_advantages(torch.tensor(rewards), args.advantage)
    if not torch.isfinite(adv).all():
        raise InvalidReward("Nonfinite group advantage")
    return list(zip(seqs, adv.tolist())), sum(r >= 1 for r in rewards)


def backward_group(model, group, device, scale):
    # One update per sampled group, no stale-policy reuse. Free each graph immediately.
    from nanochat.stage_prefetch import batches, pair_plan
    source = ((adv, pair_plan([seq])[0]) for seq, adv in group if adv)
    for advantage, (inputs, targets) in batches(source, device):
        logits = model(inputs)
        loss = -completion_logps(logits, targets).sum() * advantage
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite policy loss")
        (loss * (scale / len(group))).backward()


if __name__ == "__main__":
    from scripts.stage_train import main
    main("rlvr")
