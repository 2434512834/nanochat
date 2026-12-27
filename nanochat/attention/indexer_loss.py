"""Chunked dense local teacher for DSA index-only training and diagnostics."""
import torch

from .selection import stable_indices


def _index_loss(layer, x, q, k, visible, target, selected_only=False):
    iq = layer.index_q(x).view(*x.shape[:2], layer.index_heads, layer.index_dim)
    scores = layer._scores(iq, layer.index_k(k.mean(2)), layer.index_weight(x), visible)
    logits = scores
    support = visible
    if selected_only:
        ids = stable_indices(scores.detach(), layer.top_k)
        logits = layer.prune(scores.gather(-1, ids))
        support = logits.isfinite()
        # Each main-attention head normalizes over the deployed sparse support.
        # Averaging dense probabilities first would reweight heads by retained mass.
        with torch.no_grad():
            target = 0.
            rows = torch.arange(q.size(0), device=q.device)[:, None, None]
            for h in range(q.size(2)):
                key = k[:, :, h * k.size(2) // q.size(2)]
                selected = torch.einsum("btd,btkd->btk", q[:, :, h].float(), key[rows, ids].float())
                selected = selected * q.size(-1) ** -0.5
                target = target + selected.masked_fill(~support, -torch.inf).softmax(-1)
            target = target / q.size(2)
    logp = logits.log_softmax(-1).masked_fill(~support, 0.)
    kl = (target * (target.clamp_min(1e-30).log() - logp)).sum(-1)
    return scores, kl

class IndexTeacher:
    def __init__(self, train=False, sparse_weight=1., *, selected_only=False, cuda_graph=False,
                 distance_bounds=()):
        self.index_loss = (torch.compile(_index_loss, mode="reduce-overhead", dynamic=False)
                           if train and cuda_graph else _index_loss)
        self.selected_only = selected_only
        self.sparse_weight = sparse_weight
        self.train = train
        self.rows = []
        self.distance_bounds = tuple(distance_bounds)
        if tuple(sorted(set(self.distance_bounds))) != self.distance_bounds or any(
                type(bound) is not int or bound < 1 for bound in self.distance_bounds):
            raise ValueError("Distance bounds must be strictly increasing positive integers")
        self.distance_rows = []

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
            scores, kl = self.index_loss(layer, x.detach(), q.detach(), k.detach(), visible, target, self.selected_only)
            sparse = (visible.sum(-1) > layer.top_k).expand_as(kl)
            if self.train:
                weights = 1. + (self.sparse_weight - 1.) * sparse.float()
                (weights * kl).sum().backward()
        with torch.no_grad():
            ids = stable_indices(scores, layer.top_k)
            gold = stable_indices(target.masked_fill(~visible, -torch.inf), layer.top_k)
            keep = layer.prune(scores.gather(-1, ids)).isfinite()
            support_size = keep.sum(-1) if self.selected_only else visible.sum(-1).expand_as(kl)
            selected = torch.zeros_like(target, dtype=torch.bool).scatter_(-1, ids, keep)
            recall = selected.gather(-1, gold).sum(-1) / visible.sum(-1).clamp(1, layer.top_k)
            mass = (target.gather(-1, ids) * keep).sum(-1)
            self.rows.append(torch.stack((kl.sum(), mass.sum(), recall.sum(), kl.new_tensor(kl.numel()),
                                          (mass*sparse).sum(), (recall*sparse).sum(), sparse.sum(),
                                          (support_size >= 2).sum(), (support_size == 0).sum())))
            if self.distance_bounds:
                allowed = visible.expand_as(target)
                # The rightmost visible position is the query's own key in causal attention.
                positions = torch.arange(target.size(-1), device=target.device)
                current = torch.where(allowed, positions, -1).amax(-1, keepdim=True)
                distance = current - gold
                valid_gold = allowed.gather(-1, gold) & sparse.unsqueeze(-1)
                hits = selected.gather(-1, gold)
                teacher_mass = target.gather(-1, gold)
                totals = []
                start = 0
                for end in (*self.distance_bounds, None):
                    within = valid_gold & (distance >= start)
                    if end is not None:
                        within = within & (distance < end)
                        start = end
                    matched = within & hits
                    totals.append(torch.stack((within.sum(), matched.sum(), (within * teacher_mass).sum(),
                                               (matched * teacher_mass).sum())).double())
                invalid = (keep & ~allowed.gather(-1, ids)).sum()
                self.distance_rows.append((torch.stack(totals), invalid))

    def summary(self):
        if not self.rows:
            raise ValueError("No DSA indexer evaluated")
        kl, mass, recall, n, sm, sr, sn, effective, empty = torch.stack(self.rows).sum(0).tolist()
        self.rows.clear()
        report = dict(kl=kl/n, attention_mass=mass/n, recall=recall/n, queries=int(n),
                      kl_mean_denominator=int(n), effective_queries=int(effective),
                      single_key_queries=int(n-effective-empty), empty_support_queries=int(empty),
                      sparse_queries=int(sn), sparse_mass=sm/sn if sn else None, sparse_recall=sr/sn if sn else None)
        if self.distance_rows:
            rows, invalid = zip(*self.distance_rows)
            self.distance_rows.clear()
            totals = torch.stack(rows).sum(0).tolist()
            edges = (0, *self.distance_bounds, None)
            report["invalid_selected_keys"] = int(torch.stack(invalid).sum())
            report["sparse_teacher_distance"] = [
                dict(start=start, end=end, keys=int(count), matched=int(hits), recall=hits/count if count else None,
                     target_mass=gold_mass, selected_target_mass=matched_mass)
                for start, end, (count, hits, gold_mass, matched_mass) in zip(edges, edges[1:], totals)
            ]
        return report
