"""Chunked dense local teacher for DSA index-only training and diagnostics."""
import torch


class IndexTeacher:
    def __init__(self, train=False):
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
            x = x.detach()
            iq = layer.index_q(x).view(*x.shape[:2], layer.index_heads, layer.index_dim)
            scores = layer._scores(iq, layer.index_k(k.detach().mean(2)), layer.index_weight(x), visible)
            logp = scores.log_softmax(-1).masked_fill(~visible, 0.)
            kl = (target * (target.clamp_min(1e-30).log() - logp)).sum(-1)
            if self.train:
                kl.sum().backward()
        with torch.no_grad():
            ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :layer.top_k]
            gold = target.argsort(dim=-1, descending=True, stable=True)[..., :layer.top_k]
            selected = torch.zeros_like(target, dtype=torch.bool).scatter_(-1, ids, True) & visible
            recall = selected.gather(-1, gold).sum(-1) / selected.sum(-1).clamp_min(1)
            mass = target.gather(-1, ids).sum(-1)
            self.rows.append(torch.stack((kl.sum(), mass.sum(), recall.sum(), kl.new_tensor(kl.numel()))))

    def summary(self):
        if not self.rows:
            raise ValueError("No DSA indexer evaluated")
        kl, mass, recall, n = torch.stack(self.rows).sum(0).tolist()
        self.rows.clear()
        return dict(kl=kl/n, attention_mass=mass/n, recall=recall/n, queries=int(n))
