"""Stable top-k with the earliest key winning ties, including padding."""
import torch


def stable_sort_limit(is_cuda, budget):
    # Radix sorting short CUDA rows is cheaper than launching several
    # selection kernels. Prefer it until long-context selection pays off.
    return max(8192 if is_cuda else 256, 4 * budget)


@torch.no_grad()
def stable_indices(scores, budget):
    n = scores.size(-1)
    if n <= stable_sort_limit(scores.is_cuda, budget):
        return scores.argsort(dim=-1, descending=True, stable=True)[..., :budget]
    # Find the boundary without sorting the full context. Resolve ties before
    # ordering the smaller set, so future masked keys cannot change the result.
    limit = scores.topk(budget, sorted=False).values.amin(-1, keepdim=True)
    above = scores > limit
    equal = scores == limit
    room = budget - above.sum(-1, keepdim=True)
    take = above | (equal & (equal.cumsum(-1, dtype=torch.int32) <= room))
    pos = torch.arange(n, device=scores.device, dtype=torch.int32)
    ids = torch.where(take, pos, n).topk(budget, largest=False).indices
    order = scores.gather(-1, ids).argsort(dim=-1, descending=True, stable=True)
    return ids.gather(-1, order)
