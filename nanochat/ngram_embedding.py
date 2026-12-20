"""Causal hashed bigram embedding. No lookup contribution at sequence boundaries."""
import torch
from torch import nn


class BigramEmbedding(nn.Embedding):
    def forward(self, ids, starts, previous):
        first = torch.zeros_like(ids[:, :1]) if previous is None else previous
        left = torch.cat((first, ids[:, :-1]), dim=1)
        buckets = (left.long() * 1000003 + ids.long()).remainder(self.num_embeddings)
        values = super().forward(buckets)
        if previous is None:
            values = torch.cat((values[:, :1] * 0, values[:, 1:]), dim=1)
        if starts is not None:
            values = values.masked_fill(starts.unsqueeze(-1), 0)
        return values


class MultiScaleNgramEmbedding(nn.Module):
    """Sum independent hashed tables for orders 2 through max_order.

    For chunked input prepend max_order - 1 context tokens and their starts.
    """

    def __init__(self, buckets, dim, max_order=3):
        super().__init__()
        if max_order < 2 or buckets < 1:
            raise ValueError("Expected positive buckets and max_order >= 2")
        self.tables = nn.ModuleList(nn.Embedding(buckets, dim) for _ in range(max_order - 1))

    def forward(self, ids, starts=None):
        valid = torch.ones_like(ids, dtype=torch.bool)
        boundary = torch.zeros_like(valid) if starts is None else starts.bool().clone()
        boundary[:, :1] = True
        left = hashes = ids.long()
        result = 0
        for table in self.tables:
            left = nn.functional.pad(left[:, :-1], (1, 0))
            hashes = (left * 1000003 + hashes * 9176).remainder(table.num_embeddings)
            valid = valid & ~boundary
            boundary = nn.functional.pad(boundary[:, :-1], (1, 0))
            result = result + table(hashes).masked_fill(~valid.unsqueeze(-1), 0)
        return result


class LayerHashEmbedding(nn.Module):
    """Independent prime-sized head tables for second- and third-order hashes."""

    def __init__(self, buckets, width, vocab_size, eos):
        super().__init__()
        from math import gcd, isqrt
        heads = gcd(width, 16)
        if heads < 2:
            raise ValueError("Layer n-gram embedding requires an even width")
        sizes = []
        candidate = buckets
        while len(sizes) < heads:
            if all(candidate % divisor for divisor in range(2, isqrt(candidate) + 1)):
                sizes.append(candidate)
            candidate += 1
        self.sizes = tuple(sizes)
        self.eos = eos
        self.offsets = tuple(sum(sizes[:i]) for i in range(heads))
        self.table = nn.Embedding(((sum(sizes) + 511) // 512) * 512, width // heads)
        mask = 2**64 - 1
        gamma = 0x9E3779B97F4A7C15
        factors = []
        for index in range(3):
            # One step selects the head seed; SplitMix64 advances once more.
            value = (1234 + gamma * (index + 2)) & mask
            value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
            value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
            value ^= value >> 31
            factors.append(2 * (value % max(1, ((2**63 - 1) // vocab_size) // 2)) + 1)
        self.factors = tuple(factors)

    def forward(self, ids, starts):
        from torch.nn import functional as F
        eos = self.eos if self.eos is not None else 0
        ids = ids.long()
        boundary = torch.zeros_like(ids, dtype=torch.bool) if starts is None else starts.bool()
        if self.eos is not None:
            boundary = boundary | F.pad(ids[:, :-1] == eos, (1, 0))
        segments = boundary.long().cumsum(1)
        mixed = ids * self.factors[0]
        blocks = []
        half = len(self.sizes) // 2
        for shift in (1, 2):
            previous = F.pad(ids, (shift, 0), value=eos)[:, :ids.size(1)]
            prior_segment = F.pad(segments, (shift, 0), value=-1)[:, :ids.size(1)]
            mixed = mixed ^ (previous.masked_fill(segments != prior_segment, eos) * self.factors[shift])
            sl = slice((shift - 1) * half, shift * half)
            blocks.append(mixed.unsqueeze(-1) % ids.new_tensor(self.sizes[sl]) + ids.new_tensor(self.offsets[sl]))
        return self.table(torch.cat(blocks, -1)).flatten(-2)


class LayerNgramEmbedding(nn.Module):
    """Inject bigram and trigram values with a causal dilated convolution."""

    def __init__(self, buckets, width, vocab_size, eos, *, num_streams=4):
        super().__init__()
        from nanochat.attention_common import Linear
        self.lookup = LayerHashEmbedding(buckets, width, vocab_size, eos)
        self.key = Linear(width, num_streams * width, bias=False)
        self.value = Linear(width, width, bias=False)
        self.taps = nn.Parameter(torch.empty(4, num_streams * width))
        self.norm_key = nn.Parameter(torch.ones(num_streams, width))
        self.norm_query = nn.Parameter(torch.ones(num_streams, width))
        self.norm_conv = nn.Parameter(torch.ones(num_streams, width))

    def reset_parameters(self):
        nn.init.normal_(self.lookup.table.weight, std=0.02)
        self.key.reset_parameters()
        self.value.reset_parameters()
        for scale in (self.norm_key, self.norm_query, self.norm_conv):
            nn.init.ones_(scale)
        # Qwen4 initializes the PLE depthwise convolution at zero so the
        # lexical injection starts without a convolutional contribution.
        nn.init.zeros_(self.taps)

    def forward(self, streams, ids, starts, cached):
        import torch.nn.functional as F
        single = streams.ndim == 3
        if single:
            streams = streams.unsqueeze(-2)
        length = ids.size(1)
        if cached is not None:
            ids = torch.cat((cached[0], ids), 1)
        features = self.lookup(ids, starts)[:, -length:].to(streams.dtype)
        norm_shape = (streams.size(-1),)
        keys = F.rms_norm(self.key(features).reshape_as(streams).float(), norm_shape, eps=1e-6)
        query = F.rms_norm(streams.float(), norm_shape, eps=1e-6)
        score = ((keys * self.norm_key) * (query * self.norm_query)).sum(-1, keepdim=True) * streams.size(-1) ** -0.5
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        values = self.value(features).unsqueeze(-2) * gate.to(streams.dtype)
        normalized = (F.rms_norm(values.float(), norm_shape, eps=1e-6) * self.norm_conv).to(streams.dtype).flatten(-2)
        history = normalized[:, :0] if cached is None else cached[1]
        context = torch.cat((history, normalized), 1)
        padded = F.pad(context, (0, 0, 9, 0))
        frames = padded.unfold(1, 10, 1)[:, -length:, :, ::3]
        if starts is not None:
            segments = starts.long().cumsum(1)
            neighbors = F.pad(segments, (9, 0), value=-1).unfold(1, 10, 1)[..., ::3]
            frames = frames * (neighbors == segments.unsqueeze(-1)).unsqueeze(-2)
        conv = (frames * self.taps.T.to(frames.dtype)).sum(-1)
        output = streams + values + F.silu(conv).reshape_as(streams)
        return (output.squeeze(-2) if single else output), (ids[:, -2:].clone(), context[:, -9:].clone())
