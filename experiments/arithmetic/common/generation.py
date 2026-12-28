"""Shared greedy token loop; each experiment retains its decoding rules."""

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
