"""Qwen-style micro-block selection with a masked PyTorch SDPA reference path."""
import torch
import torch.nn.functional as F

from nanochat.attention_common import CausalSelfAttention, Linear, apply_rotary_emb


class QwenSparseAttention(CausalSelfAttention):
    group = 4

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.budget = config.qsa_budget
        self.index_heads = min(4, self.n_head)
        self.index_q = Linear(self.n_embd, self.index_heads * self.head_dim, bias=False)
        self.index_k = Linear(self.n_embd, self.head_dim, bias=False)
        self.gate = Linear(self.n_embd, self.n_embd, bias=False)

    def _mask(self, iq, ik, cos, sin, document_mask):
        b, s, d = ik.shape
        t = iq.size(1)
        pos = torch.arange(s, device=iq.device)
        if document_mask is None:
            starts = torch.zeros((b, s), device=iq.device, dtype=torch.long)
        else:
            if isinstance(document_mask, tuple):
                segments = document_mask[1]
                change = segments[:, 1:] != segments[:, :-1]
            else:
                change = ~document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
            starts = (F.pad(change, (1, 0)) * pos).cummax(1).values
        # Start a fresh group at each packed document boundary.
        local = pos - starts
        groups = (local % self.group == 0).long().cumsum(1) - 1
        count = s if document_mask is not None else (s + self.group - 1) // self.group
        pooled = ik.new_zeros(b, count, d).scatter_add(
            1, groups.unsqueeze(-1).expand_as(ik), ik / self.group)
        first = groups.new_full((b, count), s).scatter_reduce(
            1, groups, pos.expand(b, s), reduce="amin")
        rows = torch.arange(b, device=iq.device)[:, None]
        idx = first.clamp_max(s - 1)
        keys = apply_rotary_emb(F.rms_norm(pooled, (d,)).unsqueeze(2),
                                cos[rows, idx], sin[rows, idx]).squeeze(2)
        scores = torch.einsum("bthd,bsd->bths", iq.float(), keys.float())
        scores = scores.relu().sum(2) * d ** -0.5
        tail = starts[:, -t:] + ((local[:, -t:] + 1) // self.group) * self.group
        complete = (first[:, None] >= starts[:, -t:, None]) & (first[:, None] < tail.unsqueeze(-1))
        scores = scores.masked_fill(~complete, -torch.inf)
        chosen = scores.argsort(dim=-1, descending=True, stable=True)[..., :self.budget // self.group]
        selected = torch.zeros_like(complete).scatter(-1, chosen, True) & complete
        token_groups = groups[:, None].expand(b, t, s)
        unfinished = (pos >= tail.unsqueeze(-1)) & (pos <= pos[-t:, None])
        visible = selected.gather(-1, token_groups) | unfinished
        # Straight-through gradient for the discrete selection during training.
        proxy = scores.masked_fill(~selected, 0).gather(-1, token_groups)
        return (proxy - proxy.detach()).masked_fill(~visible, -torch.inf)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None):
        b, t, c = x.shape
        q, k, v = self.project(x, cos_sin)
        iq = self.index_q(x).view(b, t, self.index_heads, self.head_dim)
        iq = apply_rotary_emb(F.rms_norm(iq, (self.head_dim,)), *cos_sin)
        ik = self.index_k(x)
        cos, sin = (a.expand(b, -1, -1, -1) for a in cos_sin)
        if kv_cache is not None:
            start = _validated_pos
            end = start + t
            kc, vc = kv_cache.get_layer_cache(self.layer_idx)
            kc[:, start:end].copy_(k)
            vc[:, start:end].copy_(v)
            k, v = kc[:, :end], vc[:, :end]
            if start:
                ik, cos, sin = (torch.cat((prev, new), 1) for prev, new in
                                zip(kv_cache.hybrid[self.layer_idx], (ik, cos, sin)))
            kv_cache.pending_hybrid[self.layer_idx] = (ik, cos, sin)
        mask = self._mask(iq, ik, cos, sin, document_mask).to(q.dtype)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), attn_mask=mask[:, None])
        return self.c_proj(y.transpose(1, 2).reshape(b, t, c) * self.gate(x).sigmoid())
