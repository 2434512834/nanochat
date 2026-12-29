"""On-policy group updates on verified single- and multi-turn tasks."""
import torch

from nanochat.rollout import InvalidReward, sample_group
from nanochat.readout import process_means, process_runs, require_process_sharing
from nanochat.stage_objectives import completion_logps
from nanochat.training_routes.advantages import group_advantages, verifiable_group_signal
from scripts.reward_train import feature


@torch.no_grad()
def learned_score(tok, reference, prefix, text, head, weight):
    # Process labels refer to successive newline-separated answer prefixes.
    lines = text.splitlines() if head["kind"] == "process" else [text]
    if not lines or len(lines) > 32 or any(not line.strip() for line in lines):
        return 0.
    shared = head.get("share_process_prefixes", False)
    if shared:
        require_process_sharing(reference)
    scores, steps = [], []
    for end in range(1, len(lines)+1):
        body = tok.encode("\n".join(lines[:end]))
        ids = prefix + body + [tok.encode_special("<|assistant_end|>")]
        if not body or len(ids) > reference.config.sequence_len:
            return 0.
        if shared:
            steps.append((ids, len(prefix), len(ids) - 1, None))
        else:
            scores.append(feature(reference, ids, len(prefix)) @ weight + head["bias"])
    if shared:
        for ids, start, stop, boundaries in process_runs(steps):
            x = torch.tensor([ids], device=weight.device)
            hidden = reference(x, logits_mode="hidden")[0]
            for vector, _ in process_means(hidden, start, stop, boundaries):
                scores.append(vector @ weight + head["bias"])
            del hidden
    # A minimum can hide +inf in an intermediate process score. Mark bad
    # logits before reduction and reuse the existing single device readback.
    logits = torch.stack(scores)
    score = logits.masked_fill(~torch.isfinite(logits), torch.nan).min().sigmoid().item()
    if not 0 <= score <= 1:
        raise InvalidReward("Nonfinite learned reward")
    return score


@torch.no_grad()
def rollout(model, tok, example, rng, limit, args, scorer=None, *, evaluate=False, tasks=None):
    samples = sample_group(model, tok, example, rng, limit, args, scorer, evaluate, tasks,
                           **({"include_raw": True} if scorer and not evaluate else {}))
    if evaluate:
        _, rewards = zip(*samples)
        return int(rewards[0] >= 1)
    if scorer:
        seqs, rewards, raw = zip(*samples)
    else:
        seqs, raw = zip(*samples)
        rewards = raw
    rewards, _ = verifiable_group_signal(torch.tensor(raw, dtype=torch.float32),
                                         torch.tensor(rewards, dtype=torch.float32))
    adv = group_advantages(rewards, args.advantage)
    if not torch.isfinite(adv).all():
        raise InvalidReward("Nonfinite group advantage")
    return list(zip(seqs, adv.tolist())), sum(r >= 1 for r in raw)


def backward_group(model, group, device, scale, *, active_only=False, temperature=1.0):
    # One update per sampled group, no stale-policy reuse. Free each graph immediately.
    from nanochat.stage_prefetch import batches
    from nanochat.training_routes.policy import action_rows, token_logps, trajectory_plan
    source = ((adv, trajectory_plan(action_rows(seq) if active_only else seq)) for seq, adv in group if adv)
    for advantage, rows in batches(source, device):
        if active_only:
            logps = token_logps(model, rows, device, temperature=temperature)
        else:
            inputs, targets = rows
            logits = model(inputs)
            logps = completion_logps(logits if temperature == 1.0 else logits.float() / temperature, targets)
        loss = -logps.sum() * advantage
        if not torch.isfinite(loss):
            raise InvalidReward("Nonfinite policy loss")
        (loss * (scale / len(group))).backward()


if __name__ == "__main__":
    from scripts.stage_train import main
    main("rlvr")
