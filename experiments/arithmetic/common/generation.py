"""Shared greedy token loop; each experiment retains its decoding rules."""

from collections import defaultdict

import torch


@torch.no_grad()
def greedy_tokens(model, prompts, max_tokens):
    model.eval()
    x = prompts
    for _ in range(max_tokens):
        token = model(x, logits_mode="last").argmax(-1)
        x = torch.cat((x, token), dim=1)
    return x[:, prompts.size(1):]


def decode_until_eos(tokenizer, ids, eos):
    end = ids.index(eos) if eos in ids else len(ids)
    return tokenizer.decode(ids[:end]), eos in ids, ids[:end + 1]


def verify_generation_record(tokenizer, eos, record, text_field):
    ids = record.get("generated_ids")
    if (not isinstance(ids, list) or any(type(value) is not int or not 0 <= value < tokenizer.get_vocab_size()
                                        for value in ids) or eos in ids[:-1]):
        raise ValueError("Invalid generated token IDs or tokens after EOS")
    text, ended, _ = decode_until_eos(tokenizer, ids, eos)
    if (text, ended) != (record.get(text_field), record.get("ended")):
        raise ValueError("Generation text or EOS disagrees with recorded token IDs")


@torch.inference_mode()
def generate_rows(model, prompts, eos, *, max_tokens=None, batch_size=64):
    """Group prompts by their real length so generation slots never begin after padding."""
    model.eval()
    context = model.config.sequence_len
    device = next(model.parameters()).device
    groups = defaultdict(list)
    for index, ids in enumerate(prompts):
        if not 0 < len(ids) < context:
            raise ValueError(f"Generation prompt needs a nonempty prefix shorter than context {context}")
        groups[len(ids)].append((index, ids))
    output = [[] for _ in prompts]
    for length, rows in groups.items():
        budget = context - length if max_tokens is None else min(context - length, max_tokens)
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            tokens = torch.tensor([ids for _, ids in batch], device=device)
            finished = torch.zeros(len(batch), dtype=torch.bool, device=device)
            for _ in range(budget):
                token = model(tokens, logits_mode="last").argmax(-1)
                tokens = torch.cat((tokens, token.masked_fill(finished[:, None], eos)), dim=1)
                finished |= token.squeeze(-1).eq(eos)
                if finished.all().item():
                    break
            for (index, _), ids in zip(batch, tokens[:, length:].tolist(), strict=True):
                output[index] = ids[:ids.index(eos) + 1] if eos in ids else ids
    return output
