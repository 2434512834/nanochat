"""Mixed Muon and AdamW optimizer for post-training stages."""

import torch

from .update_watch import watch_updates


def make_optimizer(model, args):
    # Low-rate AdamW embedding updates need FP32 tables on fresh and resumed runs.
    for table in model.modules():
        if isinstance(table, torch.nn.Embedding) and table.weight.requires_grad:
            table.float()
    actor = getattr(model, "actor", model)
    optimizer = actor.setup_optimizer(
        unembedding_lr=args.lr, embedding_lr=args.lr, matrix_lr=args.lr,
        scalar_lr=args.lr, weight_decay=0.01, adamw_weight_decay=0.01,
    )
    if actor is not model:
        critic = [p for p in model.critic.parameters() if p.requires_grad]
        if critic:
            optimizer.add_param_group(dict(kind="adamw", params=critic, lr=args.lr,
                                           initial_lr=args.lr, betas=(0.9, 0.999),
                                           eps=1e-8, weight_decay=0.01))
    # StageGroup synchronizes gradients before clipping and stepping.
    optimizer.distributed = False
    watch_updates(optimizer)
    return optimizer
