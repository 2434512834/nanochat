"""Sorted sparse dispatch with optional per-device experts. Optional cross-rank dispatch for replicated CPT."""
import torch
from torch import nn


def build_ffn(config, make_ffn):
    return SparseExperts(config, make_ffn) if config.experts else make_ffn(config)


class SparseExperts(nn.Module):
    def __init__(self, config, make_ffn):
        super().__init__()
        self.router = nn.Linear(config.n_embd, config.experts, bias=False)
        self.experts = nn.ModuleList(make_ffn(config) for _ in range(config.experts))
        self.shared = make_ffn(config) if config.shared_expert else None
        self.k = config.expert_top_k

    def init_router(self, scale):
        nn.init.uniform_(self.router.weight, -scale, scale)

    def forward(self, x, report=False):
        flat = x.flatten(0, -2)
        logits = self.router(flat.float())
        probabilities = logits.softmax(-1)
        weights, indices = probabilities.topk(self.k, dim=-1)
        # Keep the router derivative for top-1 dispatch.
        if self.k > 1:
            weights = weights / weights.sum(-1, keepdim=True)
        result = self.shared(flat) if self.shared is not None else torch.zeros_like(flat)
        # Bucket once, then combine all contributions in one scatter.
        assignments = indices.flatten()
        order = assignments.argsort(stable=True)
        sizes = torch.bincount(assignments, minlength=len(self.experts)).tolist()
        rows = order // self.k
        sorted_tokens = flat.index_select(0, rows)
        if getattr(self, "cross_rank", False) and torch.is_grad_enabled():
            output = dispatch_ranks(self.experts, sorted_tokens, sizes)
        else:
            output = local_dispatch(self.experts, sorted_tokens, sizes)
        weighted = output * weights.flatten().index_select(0, order)[:, None].to(output.dtype)
        result = result.index_add(0, rows, weighted.to(result.dtype))
        if report:
            counts = probabilities.new_tensor(sizes)
            load = counts / indices.numel()
            balance = len(self.experts) * (load * probabilities.mean(0)).sum()
            z_loss = logits.logsumexp(-1).square().mean()
            return result.view_as(x), balance, z_loss
        return result.view_as(x)


def local_dispatch(experts, tokens, sizes):
    return torch.cat([expert(batch.to(device)).to(tokens.device)
                      for expert, batch in zip(experts, tokens.split(sizes))
                      for device in [next(expert.parameters()).device]])


def dispatch_ranks(experts, tokens, sizes):
    """Contiguous expert ownership. Reverse exchange restores sorted token order."""
    import torch.distributed as dist
    from torch.distributed.nn.functional import all_to_all_single

    world, rank = dist.get_world_size(), dist.get_rank()
    width = len(experts) // world
    counts = torch.tensor(sizes, device=tokens.device, dtype=torch.long)
    incoming = torch.empty_like(counts)
    dist.all_to_all_single(incoming, counts)
    send = counts.view(world, width).sum(1).tolist()
    recv = incoming.view(world, width).sum(1).tolist()
    buf = tokens.new_empty(sum(recv), tokens.size(1))
    remote = all_to_all_single(buf, tokens, recv, send)
    # Source-major segments -> expert-major batches -> source-major segments.
    ids = torch.arange(width, device=tokens.device).repeat(world).repeat_interleave(incoming)
    perm = ids.argsort(stable=True)
    local = experts[rank*width:(rank+1)*width]
    output = local_dispatch(local, remote[perm], incoming.view(world, width).sum(0).tolist())
    return all_to_all_single(torch.empty_like(tokens), output[perm.argsort()].contiguous(), send, recv)

