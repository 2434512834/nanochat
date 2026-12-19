"""DeepSeek V4.1 Flash style compressed sparse attention, scaled reference implementation."""
import torch
import torch.nn.functional as F
from torch import nn

from nanochat.attention_common import Linear, apply_rotary_emb


class CompressedSparseAttention(nn.Module):
    """Repeat Full, Reindex and Reuse within a single model forward."""
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.mode = layer_idx % 3
        self.heads = config.n_head
        c = config.n_embd
        self.dim = d = c // config.n_head
        self.budget = config.sparse_budget
        self.c_q = Linear(c, c, bias=False)
        self.c_proj = Linear(c, c, bias=False)
        if self.mode == 0:
            self.kv = Linear(c, 2 * d, bias=False)
            self.index_k = Linear(d, d, bias=False)
        if self.mode != 2:
            self.index_q = Linear(c, d, bias=False)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, shared=None):
        b, t, c = x.shape
        d = self.dim
        q = apply_rotary_emb(self.c_q(x).view(b, t, self.heads, d), *cos_sin)
        if self.mode == 0:
            shared.clear()
            k, v = self.kv(x).chunk(2, -1)
            k = apply_rotary_emb(k.unsqueeze(2), *cos_sin).squeeze(2)
            if kv_cache is not None:
                start = _validated_pos
                end = start + t
                kc, vc = kv_cache.get_layer_cache(self.layer_idx)
                kc[:, start:end, 0].copy_(k)
                vc[:, start:end, 0].copy_(v)
                k, v = kc[:, :end, 0], vc[:, :end, 0]
            s = k.size(1)
            pos = torch.arange(s, device=x.device)
            if document_mask is None:
                starts = pos.new_zeros(b, s)
            else:
                if isinstance(document_mask, tuple):
                    segments = document_mask[1]
                    changes = segments[:, 1:] != segments[:, :-1]
                else:
                    changes = ~document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
                starts = (F.pad(changes, (1, 0)) * pos).cummax(1).values
            # Only include complete, document-aligned groups preceding the local window.
            ends = (pos - starts) % 4 == 3
            distance = pos[-t:, None] - pos
            same = pos >= starts[:, -t:, None]
            eligible = same & ends[:, None] & (distance >= 4)
            # Keep the uncompressed remainder adjacent to the four local tokens.
            available = (pos[-t:] - starts[:, -t:] + 1 - 4).clamp_min(0)
            local_start = starts[:, -t:] + (available // 4) * 4
            local = (pos >= local_start.unsqueeze(-1)) & (distance >= 0)

            def compress(a):
                return F.pad(a, (0, 0, 3, 0)).unfold(1, 4, 1).mean(-1)

            ck, cv = compress(k), compress(v)
            shared.update(keys=torch.cat((ck, k), 1), values=torch.cat((cv, v), 1),
                          index=self.index_k(ck), candidates=eligible, local=local)
        if self.mode != 2:
            scores = self.index_q(x).float() @ shared["index"].float().transpose(1, 2)
            scores = scores.masked_fill(~shared["candidates"], -torch.inf)
            order = scores.argsort(dim=-1, descending=True, stable=True)
            def select(n):
                return torch.zeros_like(scores, dtype=torch.bool).scatter(
                    -1, order[..., :n], True) & scores.isfinite()
            chosen = select(self.budget)
            if self.mode == 0:
                shared["candidates"] = select(2 * self.budget)
            proxy = scores.masked_fill(~chosen, 0)
            sparse = (proxy - proxy.detach()).masked_fill(~chosen, -torch.inf)
            local = torch.zeros_like(scores).masked_fill(~shared["local"], -torch.inf)
            # Each query has at most seven uncompressed positions. Keep only
            # selected entries for SDPA instead of attending to 2*S masked keys.
            n = scores.size(-1)
            recent = torch.arange(n-t, n, device=x.device)[:, None] - torch.arange(7, device=x.device)
            recent = recent.clamp_min(0).expand(b, -1, -1)
            local_bias = local.gather(-1, recent)
            pad = torch.arange(7, device=x.device) > torch.arange(n-t, n, device=x.device)[:, None]
            selected = order[..., :self.budget]
            shared["ids"] = torch.cat((selected, recent + n), -1)
            shared["mask"] = torch.cat((sparse, local), -1).to(q.dtype)
            shared["compact"] = torch.cat((sparse.gather(-1, selected),
                                        local_bias.masked_fill(pad, -torch.inf)), -1).to(q.dtype)
        rows = torch.arange(b, device=x.device)[:, None, None]
        out = []
        for start in range(0, t, 64):
            ids = shared["ids"][:, start:start+64]
            out.append(F.scaled_dot_product_attention(
                q[:, start:start+64], shared["keys"][rows, ids], shared["values"][rows, ids],
                attn_mask=shared["compact"][:, start:start+64, None]))
        return self.c_proj(torch.cat(out, 1).reshape(b, t, c))
