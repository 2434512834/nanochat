"""Mixed Muon and AdamW optimizer for post-training stages."""

import torch
import torch.distributed as dist

from .update_watch import watch_updates

STAGE_OPTIMIZER_LAYOUT = "muon_adamw_stage_sum_v1"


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
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if actor is not model:
        critic = [p for p in model.critic.parameters() if p.requires_grad]
        if critic:
            optimizer.add_param_group(dict(kind="adamw", params=critic, lr=args.lr,
                                           initial_lr=args.lr, betas=(0.9, 0.999),
                                           eps=1e-8, weight_decay=0.01,
                                           **({"shard_small": True} if distributed else {})))
    optimizer.distributed = optimizer.sum_gradients = distributed
    if distributed:
        optimizer.set_gradient_policy(1.0)
    watch_updates(optimizer)
    return optimizer


def prepare_stage_update(trainable, group, check=None):
    """Preserve single-rank clipping and validate sharded gradients before mutation."""
    if group.size > 1:
        return {"pre_update": check} if check is not None else {}
    norm = torch.nn.utils.clip_grad_norm_(trainable.parameters(), 1.0, error_if_nonfinite=True)
    if check is not None:
        check(norm)
    return {}


def validate_stage_optimizer_layout(contract, world_size):
    if not isinstance(contract, dict):
        return
    if contract.get("world_size", 1) != world_size:
        raise ValueError("Stage optimizer world size differs from the checkpoint; resharding is unsupported")
    if world_size > 1 and contract.get("optimizer_state_layout") != STAGE_OPTIMIZER_LAYOUT:
        raise ValueError("Stage optimizer checkpoint has no compatible state sharding layout")


def optimizer_shard_metadata(trainable, optimizer, group):
    """Bind rank-local state slots to the ordered parameters of the current model."""
    names = {param: name for name, param in trainable.named_parameters()}
    return {
        "layout": STAGE_OPTIMIZER_LAYOUT, "rank": group.rank, "world_size": group.size,
        "param_groups": [
            {"kind": row["kind"], "expert_local": row.get("expert_local", False),
             "shard_small": row.get("shard_small", False),
             "parameters": [(names[p], tuple(p.shape), str(p.dtype)) for p in row["params"]]}
            for row in optimizer.param_groups
        ],
    }
