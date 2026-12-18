"""Single-device on-policy group updates on verified text/number tasks."""
import torch

from nanochat.fixed_eval import score_completion
from nanochat.stage_objectives import completion_logps
from nanochat.training_routes.advantages import group_advantages
from scripts.reward_train import feature


@torch.no_grad()
def learned_score(tok, reference, prefix, text, head, weight):
    # Process labels refer to successive newline-separated answer prefixes.
    lines = text.splitlines() if head["kind"] == "process" else [text]
    if len(lines) > 32 or any(not line.strip() for line in lines):
        return 0.
    scores = []
    for end in range(1, len(lines)+1):
        body = tok.encode("\n".join(lines[:end]))
        ids = prefix + body + [tok.encode_special("<|assistant_end|>")]
        if not body or len(ids) > reference.config.sequence_len:
            return 0.
        scores.append(feature(reference, ids, len(prefix)) @ weight + head["bias"])
    return torch.stack(scores).min().sigmoid().item()


@torch.no_grad()
def rollout(model, tok, example, rng, limit, args, scorer=None, *, evaluate=False):
    ids, labels = example[0]
    start = next(i for i, t in enumerate(labels) if t != -100) + 1
    prefix = list(ids[:start])
    answer = tok.decode(list(labels[start-1:-1]))
    stop = tok.encode_special("<|assistant_end|>")
    special = {tok.encode_special(s) for s in tok.get_special_tokens()}
    seqs, rewards = [], []
    for _ in range(1 if evaluate else args.group_size):
        reply = []
        for t in model.generate(prefix, min(args.reply_budget, limit-start),
                                temperature=0. if evaluate else 1., seed=0 if evaluate else rng.randrange(2**31)):
            reply.append(t)
            if t in special:
                break
        if not reply:
            raise ValueError("Empty rollout")
        text = tok.decode(reply[:-1]).strip() if reply[-1] == stop else ""
        valid = bool(text) and "\ufffd" not in text
        score = float(valid and score_completion(args.verifier, answer, text))
        if scorer and valid:
            score += 0.25 * scorer(prefix, text)
        rewards.append(score)
        seqs.append((prefix + reply[:-1], [-100] * (start-1) + reply))
    if evaluate:
        return int(rewards[0] >= 1)
    adv = group_advantages(torch.tensor(rewards), args.advantage)
    if not torch.isfinite(adv).all():
        raise ValueError("Nonfinite group advantage")
    return list(zip(seqs, adv.tolist())), sum(r >= 1 for r in rewards)


def backward_group(model, group, device, scale):
    # One update per sampled group, no stale-policy reuse. Free each graph immediately.
    for (ids, labels), advantage in group:
        if not advantage:
            continue
        logits = model(torch.tensor([ids], device=device))
        loss = -completion_logps(logits, torch.tensor([labels], device=device)).sum() * advantage
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite policy loss")
        (loss * (scale / len(group))).backward()


if __name__ == "__main__":
    from scripts.stage_train import main
    main("rlvr")
