"""Causal gated delta recurrence with a depthwise short convolution."""
import torch
from torch import nn
import torch.nn.functional as F

from nanochat.attention_common import Linear
from nanochat.training_routes.recompute import recompute
from .delta_chunk import chunk_delta


class GatedDeltaNet(nn.Module):
    updates = 1
    channel_decay = False
    parallel_stride = 256
    serial_stride = 64
    checkpoint_scan = True

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        c, h = config.n_embd, config.n_head
        self.heads, self.dim = h, c // h
        channels = (1 + 2 * self.updates) * c
        self.qkv = Linear(c, channels, bias=False)
        # Each row stores the four temporal taps for one Q/K/V channel.
        self.taps = nn.Parameter(torch.empty(channels, 4))
        self.rates = Linear(c, (c if self.channel_decay else h) + h * self.updates, bias=False)
        self.gate = Linear(c, c, bias=False)
        self.c_proj = Linear(c, c, bias=False)

    # Avoid unrolling an entire context into a single compiled graph.
    @torch.compiler.disable
    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None):
        b, t, c = x.shape
        h, d = self.heads, self.dim
        if kv_cache is not None and _validated_pos:
            state, history = kv_cache.hybrid[self.layer_idx]
        else:
            state = x.new_zeros(b, h, d, d, dtype=torch.float32)
            history = x.new_zeros(b, 3, self.taps.size(0))
        raw = self.qkv(x)
        decay, beta = self.rates(x).float().split((c if self.channel_decay else h, h * self.updates), -1)
        log_decay = -F.softplus(decay).reshape(b, t, h, -1)
        beta = beta.sigmoid().reshape(b, t, self.updates, h)
        keep = None
        if document_mask is not None:
            if isinstance(document_mask, tuple):
                segments = document_mask[1]
                same = segments[:, 1:] == segments[:, :-1]
            else:
                same = document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
            keep = F.pad(same, (1, 0), value=True)
        parallel = x.is_cuda and t >= 8 and self.parallel_stride is not None
        decay = log_decay if parallel else log_decay.exp()
        scan = chunk_delta if parallel else self._scan
        stride = self.parallel_stride if parallel else self.serial_stride
        chunks = []
        for start in range(0, t, stride):
            sl = slice(start, start + stride)
            args = (raw[:, sl], decay[:, sl], beta[:, sl], state, history,
                    None if keep is None else keep[:, sl])
            if parallel:
                args += (self.taps,)
            if self.checkpoint_scan and self.training and torch.is_grad_enabled() and kv_cache is None:
                result = recompute(scan, *args)
            else:
                result = scan(*args)
            out, state, history = result
            chunks.append(out)
        if kv_cache is not None:
            kv_cache.pending_hybrid[self.layer_idx] = (state, history)
        y = F.rms_norm(torch.cat(chunks, 1), (d,), eps=1e-6)
        return self.c_proj(y.to(x.dtype).reshape(b, t, c) * F.silu(self.gate(x)))

    def _scan(self, raw, decay, beta, state, history, keep):
        b, t, _ = raw.shape
        h, d = self.heads, self.dim
        taps = self.taps.to(raw.dtype)
        outputs = []
        for i in range(t):
            if keep is not None:
                history = history * keep[:, i, None, None]
                state = state * keep[:, i, None, None, None]
            frames = torch.cat((history, raw[:, i:i+1]), dim=1)
            history = frames[:, 1:]
            filtered = F.silu((frames * taps.T).sum(1))
            features = filtered.float().view(b, 1 + 2 * self.updates, h, d)
            q = features[:, 0]
            q = F.normalize(q, dim=-1) * d ** -0.5
            state = state * decay[:, i].unsqueeze(-1)
            for j in range(self.updates):
                k = F.normalize(features[:, 1 + 2 * j], dim=-1)
                v = features[:, 2 + 2 * j]
                error = v - (k.unsqueeze(-1) * state).sum(-2)
                delta = beta[:, i, j, :, None] * error
                state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
            outputs.append((q.unsqueeze(-1) * state).sum(-2))
        return torch.stack(outputs, 1), state, history
