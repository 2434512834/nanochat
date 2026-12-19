"""Closed-set policy over 48 Mandarin labels. Exact expectation, no rollout noise."""
from itertools import product
import torch
from scripts.daily_zh import SCENES, INTENTS, prompt, reward, load, answer

LABELS = tuple(a + "/" + b for a, b in product(SCENES, INTENTS))


def _encode(tokenizer, row):
    sequences = []
    user = {"role": "user", "content": prompt(row)}
    for label in LABELS:
        chat = {"messages": [user, {"role": "assistant", "content": label}]}
        ids, mask = tokenizer.render_conversation(chat)
        sequences.append((ids, mask.index(1)))
    return sequences


def _scores(model, sequences, batch):
    device = next(model.parameters()).device
    if batch < 1 or max(len(ids) - 1 for ids, _ in sequences) > model.config.sequence_len:
        raise ValueError("invalid daily classification batch or context")
    from nanochat.stage_prefetch import Matrix, batches

    def padded():
        for offset in range(0, len(sequences), batch):
            group = sequences[offset:offset + batch]
            width = max(len(ids) for ids, _ in group)
            yield group, Matrix([ids + [0] * (width - len(ids)) for ids, _ in group])

    for group, tokens in batches(padded(), device):
        logits = model(tokens[:, :-1].contiguous())
        scores = []
        for i, (ids, start) in enumerate(group):
            lp = logits[i, start-1:len(ids)-1].float().log_softmax(-1)
            scores.append(lp.gather(1, tokens[i, start:len(ids), None]).sum())
        yield torch.stack(scores)


def policy(model, tokenizer, row, batch=4):
    return torch.cat(list(_scores(model, _encode(tokenizer, row), batch))).log_softmax(0)


def update(model, tokenizer, optimizer, row, teacher=None, batch=4):
    if row not in load()["train"]:
        raise ValueError("training examples only")
    sequences = _encode(tokenizer, row)
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        p = torch.cat(list(_scores(model, sequences, batch))).softmax(0)
        values = p.new_tensor([reward(row, label) for label in LABELS])
        expected = p @ values
        weights = p * (values - expected)
        if teacher is not None:
            target = torch.cat(list(_scores(teacher, sequences, batch))).softmax(0).to(p)
            weights += target - p
    # d objective / d raw score already includes the softmax normalization.
    for scores, grad in zip(_scores(model, sequences, batch), weights.split(batch), strict=True):
        scores.backward(-grad)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return expected.item()


@torch.no_grad()
def classify(model, tokenizer, split="dev"):
    rows = load()[split]
    hits = 0
    for row in rows:
        label = LABELS[policy(model, tokenizer, row).argmax().item()]
        hits += label == answer(row)
    return hits / len(rows)
