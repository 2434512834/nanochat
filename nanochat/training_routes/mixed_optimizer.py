"""Muon for internal matrices, AdamW for embeddings, heads and other parameters."""

import torch

from nanochat.optim import MuonAdamW


def mixed_optimizer(model, lr, *, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8,
                    distributed=True):
    matrix_buckets = {}
    adamw = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        head_or_embedding = ("embedding" in name or "embed_tokens" in name
                             or ".wte." in name or name.startswith("wte.")
                             or "lm_head" in name or "output_head" in name)
        if param.ndim == 2 and min(param.shape) > 1 and not head_or_embedding:
            matrix_buckets.setdefault((tuple(param.shape), param.dtype), []).append(param)
        else:
            adamw.append(param)
    groups = []
    if adamw:
        groups.append(dict(kind="adamw", params=adamw, lr=lr, initial_lr=lr,
                           betas=betas, eps=eps, weight_decay=weight_decay))
    for (shape, dtype), params in sorted(matrix_buckets.items(), key=lambda item: (item[0][0], str(item[0][1]))):
        groups.append(dict(kind="muon", params=params, lr=lr, initial_lr=lr,
                           momentum=0.95, beta2=0.9, ns_steps=5, weight_decay=weight_decay,
                           block_rows=0, use_bf16=dtype == torch.bfloat16))
    if not groups:
        raise ValueError("Cannot build an optimizer without trainable parameters")
    return MuonAdamW(groups, distributed=distributed)
