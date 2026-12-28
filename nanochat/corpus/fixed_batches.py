"""Build fixed token batches for reproducible corpus experiments."""

import hashlib

import torch


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(tokenizer, texts, batches, batch, seq):
    """Preserve the fixed experiment order and mask targets at BOS boundaries."""
    ids = []
    bos = tokenizer.get_bos_token_id()
    size = batches * batch * (seq + 1)
    for start in range(0, len(texts), 512):
        for encoded in tokenizer.encode(texts[start:start + 512], prepend=bos, num_threads=1):
            ids.extend(encoded[:size - len(ids)])
            if len(ids) == size:
                break
        if len(ids) == size:
            break
    if len(ids) < size:
        raise ValueError(f"Not enough unique input tokens: {len(ids)} < {size}")
    data = torch.tensor(ids, dtype=torch.long).view(batches, batch, seq + 1)
    x, y = data[..., :-1], data[..., 1:].clone()
    y.masked_fill_(y == bos, -1)
    if not y.ne(-1).any(dim=(1, 2)).all():
        raise ValueError("No supervised tokens in a batch")
    return x.contiguous(), y
