"""Chunked dense local teacher for DSA index-only training and diagnostics."""
import torch

from .selection import stable_indices


def _index_loss(layer, x, k, visible, target):
    iq = layer.index_q(x).view(*x.shape[:2], layer.index_heads, layer.index_dim)
    scores = layer._scores(iq, layer.index_k(k.mean(2)), layer.index_weight(x), visible)
    logp = scores.log_softmax(-1).masked_fill(~visible, 0.)
    kl = (target * (target.clamp_min(1e-30).log() - logp)).sum(-1)
    return scores, kl


class IndexTeacher:
    def __init__(self, train=False, sparse_weight=1., *, cuda_graph=False):
        self.index_loss = (torch.compile(_index_loss, mode="reduce-overhead", dynamic=False)
                           if train and cuda_graph else _index_loss)
        self.sparse_weight = sparse_weight
        self.train = train
        self.rows = []

    def __call__(self, layer, x, q, k, visible):
        with torch.no_grad():
            heads = q.size(2)
            # Accumulate heads one at a time to bound dense teacher storage.
            target = 0.
            for h in range(heads):
                key = k[:, :, h * k.size(2) // heads]
                dots = q[:, :, h].float() @ key.float().transpose(1, 2)
                target = target + (dots / q.size(-1)**.5).masked_fill(~visible, -torch.inf).softmax(-1)
            target = target / heads
        with torch.set_grad_enabled(self.train):
            scores, kl = self.index_loss(layer, x.detach(), k.detach(), visible, target)
            sparse = (visible.sum(-1) > layer.top_k).expand_as(kl)
            if self.train:
                weights = 1. + (self.sparse_weight - 1.) * sparse.float()
                (weights * kl).sum().backward()
        with torch.no_grad():
            ids = stable_indices(scores, layer.top_k)
            gold = stable_indices(target.masked_fill(~visible, -torch.inf), layer.top_k)
            keep = layer.prune(scores.gather(-1, ids)).isfinite()
            selected = torch.zeros_like(target, dtype=torch.bool).scatter_(-1, ids, keep)
            recall = selected.gather(-1, gold).sum(-1) / visible.sum(-1).clamp(1, layer.top_k)
            mass = (target.gather(-1, ids) * keep).sum(-1)
            self.rows.append(torch.stack((kl.sum(), mass.sum(), recall.sum(), kl.new_tensor(kl.numel()),
                                          (mass*sparse).sum(), (recall*sparse).sum(), sparse.sum())))

    def summary(self):
        if not self.rows:
            raise ValueError("No DSA indexer evaluated")
        kl, mass, recall, n, sm, sr, sn = torch.stack(self.rows).sum(0).tolist()
        self.rows.clear()
        return dict(kl=kl/n, attention_mass=mass/n, recall=recall/n, queries=int(n),
                    sparse_queries=int(sn), sparse_mass=sm/sn if sn else None, sparse_recall=sr/sn if sn else None)
