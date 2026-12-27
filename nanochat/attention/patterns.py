"""Causal reference attention patterns for architecture comparisons."""

import torch
import torch.nn.functional as F
from torch import nn

from nanochat.training_routes.recompute import recompute
from .reference import ReferenceAttention, masked_attention as _dot_product


def _same_segment(positions, query_length, block_size):
    segments = positions // block_size
    return segments[:, -query_length:, None] == segments[:, None, :]


def _complete_blocks(positions, block_size):
    """Gather fixed-width document-local blocks with a static number of slots."""
    length = positions.size(1)
    indices = torch.arange(length, device=positions.device)
    ends = torch.where(positions % block_size == block_size - 1, indices, length)
    ends = ends.sort(dim=1).values[:, :max(1, length // block_size)]
    offsets = torch.arange(1 - block_size, 1, device=positions.device)
    indices = (ends.unsqueeze(-1) + offsets).clamp(0, length - 1)
    return ends, indices, ends < length


class LongNetAttention(ReferenceAttention):
    """Mix causal dilated segments by their softmax normalizers (arXiv:2307.02486)."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.dilated_scales = []
        size, dilation = self.block_size, 1
        while size < (config.long_window or config.sequence_len):
            size, dilation = size * 4, dilation * 2
            self.dilated_scales.append((size, dilation))

    def attend(self, x, q, k, v, positions, visible):
        query_positions = positions[:, None, -q.size(1):, None]
        key_positions = positions[:, None, None, :]
        heads = torch.arange(q.size(2), device=q.device)[None, :, None, None]
        k, v = k.float(), v.float()
        output = []
        for start in range(0, q.size(1), 128):
            query = query_positions[:, :, start:start + 128]
            count = (query // self.block_size == key_positions // self.block_size).to(torch.uint8)
            for segment, dilation in self.dilated_scales:
                offset = heads % dilation
                same_segment = query // segment == key_positions // segment
                sampled = ((query % dilation == offset) & (key_positions % dilation == offset))
                count = count + (same_segment & sampled).to(torch.uint8)
            # Repeated keys have one copy per matching pattern. A log-count
            # bias performs the same softmax without materializing those copies.
            count = count.masked_fill(~visible[:, None, start:start + 128], 0)
            bias = count.float().log()
            output.append(_dot_product(q[:, start:start + 128], k, v, bias))
        return torch.cat(output, dim=1)


class _LocalGlobalAttention(ReferenceAttention):
    """Local and global support shared by Longformer and BigBird."""

    def attention_pattern(self, positions, query_length):
        query = positions[:, -query_length:, None]
        keys = positions[:, None, :]
        query_global = (query == 0) | (query == self.block_size)
        key_global = (keys == 0) | (keys == self.block_size)
        return (query - keys <= self.local_window) | query_global | key_global

    def attend(self, x, q, k, v, positions, visible):
        return _dot_product(q, k, v, visible & self.attention_pattern(positions, q.size(1)))


class LongformerAttention(_LocalGlobalAttention):
    """Sliding attention plus two fixed document-relative global tokens (arXiv:2004.05150)."""

    def cached_context(self, x, k, v, offset):
        first = offset - self.local_window
        # A global query still needs the whole history. After the last such
        # query, only global keys and the unexpired suffix can be read.
        if offset <= self.block_size or first <= 1:
            return super().cached_context(x, k, v, offset)

        def compact(t):
            parts = [t[:, :1]]
            if first > self.block_size:
                parts.append(t[:, self.block_size:self.block_size + 1])
            return torch.cat([*parts, t[:, first:]], dim=1)

        positions = compact(torch.arange(k.size(1), device=x.device)[None])
        visible = positions[:, None, :] <= positions[:, -x.size(1):, None]
        return compact(k), compact(v), positions, visible


class BigBirdAttention(_LocalGlobalAttention):
    """Add two deterministic random past blocks to local and global links (arXiv:2007.14062)."""

    def attention_pattern(self, positions, query_length):
        pattern = super().attention_pattern(positions, query_length)
        blocks = positions // self.block_size
        query_blocks = blocks[:, -query_length:, None]
        key_blocks = blocks[:, None, :]
        # Keep the sampled graph fixed across forward, recompute and cache chunks.
        salt = self.layer_idx + 1
        hashed = ((query_blocks + 1) * 747796405 + salt * 2891336453) & 0xFFFFFFFF
        hashed = (hashed ^ (hashed >> 16)) * 1597334677 & 0xFFFFFFFF
        first = hashed.remainder(query_blocks.clamp_min(1))
        step = 1 + (hashed >> 16).remainder((query_blocks - 1).clamp_min(1))
        second = (first + step).remainder(query_blocks.clamp_min(1))
        random_links = ((key_blocks == first) | (key_blocks == second)) & (key_blocks < query_blocks)
        return pattern | random_links


class ReformerAttention(ReferenceAttention):
    """Angular LSH over a shared key space with two fixed rotation rounds (arXiv:2001.04451)."""

    routing_mask_elements = 1 << 20
    training_routing_mask_elements = 8 << 20

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        blocks = (config.sequence_len + self.block_size - 1) // self.block_size
        self.hash_width = min(32, max(2, (blocks + 1) // 2))
        self.register_buffer("hash_rotations", torch.empty(self.head_dim, 2 * self.hash_width))

    def reset_attention_parameters(self):
        generator = torch.Generator(device=self.hash_rotations.device).manual_seed(1741 + self.layer_idx)
        nn.init.normal_(self.hash_rotations, generator=generator)

    @staticmethod
    def _linear_for_routing(x, projection):
        # Keep the original activation and weight representations. A single
        # rounding after accumulation reduces shape-dependent changes to keys
        # that feed subsequent routing decisions.
        return F.linear(x.double(), projection.weight.to(x.dtype).double()).to(x.dtype)

    def _project_qkv(self, x):
        if self.training or x.device.type not in ("cpu", "cuda"):
            return super()._project_qkv(x)
        return tuple(self._linear_for_routing(x, proj) for proj in (self.c_q, self.c_k, self.c_v))

    def project_output(self, x, y):
        if self.training or y.device.type not in ("cpu", "cuda"):
            return super().project_output(x, y)
        return self._linear_for_routing(y, self.c_proj)

    @torch.no_grad()
    def _buckets(self, k):
        # Routing uses a small projection. Accumulate it in FP64 so neither
        # autocast nor TF32 can turn distinct scores into exact ties.
        dtype = torch.float64 if k.device.type in ("cpu", "cuda") else torch.float32
        with torch.autocast(k.device.type, enabled=False):
            scores = (k.to(dtype) @ self.hash_rotations.to(dtype)).unflatten(-1, (2, self.hash_width))
        # argmax takes the first slot at equality, including signed zero.
        return torch.cat((scores, -scores), dim=-1).argmax(dim=-1).permute(0, 2, 1, 3)

    def attention_layout(self, x, offset, document_mask):
        if isinstance(document_mask, tuple):
            return document_mask[0].unsqueeze(0), document_mask
        # Self-key exclusion uses token identity, not the number of visible
        # keys. A sliding window can give several positions the same count.
        positions = torch.arange(offset + x.size(1), device=x.device)[None]
        return positions, None if document_mask is None else document_mask[:, 0]

    @staticmethod
    def _read_block(query, keys, values, buckets, positions, layout, start, stop, offset):
        left, right = start + offset, stop + offset
        if keys.dtype == torch.float64 and (layout is None or isinstance(layout, tuple)):
            # Every query in this tile ends at or before right. Avoid sending
            # masked future keys through the FP64 score and value products.
            keys, values = keys[:, :right], values[:, :right]
            buckets, positions = buckets[:, :, :right], positions[:, :right]
        if isinstance(layout, tuple):
            _, segments, window = layout
            distance = positions[:, left:right, None] - positions[:, None, :]
            visible = (distance >= 0) & (segments[:, left:right, None] == segments[:, None, :keys.size(1)])
            if window >= 0:
                visible = visible & (distance <= window)
        elif layout is None:
            visible = positions[:, None, :] <= positions[:, left:right, None]
        else:
            visible = layout[:, start:stop]

        first, second = buckets.unbind(dim=-1)
        match = ((first[:, :, left:right, None] == first[:, :, None, :])
                 | (second[:, :, left:right, None] == second[:, :, None, :]))
        self_key = positions[:, left:right, None] == positions[:, None, :]
        allowed = visible[:, None] & match & ~self_key[:, None]
        support = allowed | (visible[:, None] & self_key[:, None] & ~allowed.any(dim=-1, keepdim=True))
        return _dot_product(query.to(keys.dtype), keys, values, support).to(query.dtype)

    def attend(self, x, q, k, v, positions, visible):
        batch, query_length, heads, _ = q.shape
        offset = k.size(1) - query_length
        # The training readout uses the native SDPA kernel. Keep typical
        # training batches fused and checkpoint only larger masks.
        budget = self.training_routing_mask_elements if self.training else self.routing_mask_elements
        rows = max(1, budget // (batch * heads * k.size(1)))
        buckets = self._buckets(k)
        keys, values = (k.double(), v.double()) if not self.training and q.device.type in ("cpu", "cuda") else (k, v)
        if query_length <= rows:
            return self._read_block(q, keys, values, buckets, positions, visible, 0, query_length, offset)
        # Rebuild each collision mask on backward to avoid retaining all
        # query/key tiles. Candidate rules and cache behavior remain intact.
        read = recompute if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad) else None
        parts = []
        for start in range(0, query_length, rows):
            stop = min(start + rows, query_length)
            args = (q[:, start:stop], keys, values, buckets, positions, visible, start, stop, offset)
            parts.append(self._read_block(*args) if read is None else read(self._read_block, *args))
        return torch.cat(parts, dim=1)


class LinformerAttention(ReferenceAttention):
    """Learned low-rank sequence projections over completed causal blocks (arXiv:2006.04768)."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.rank = max(1, self.block_size // 4)
        self.key_projection = nn.Parameter(torch.empty(self.rank, self.block_size))
        self.value_projection = nn.Parameter(torch.empty(self.rank, self.block_size))

    def reset_attention_parameters(self):
        nn.init.normal_(self.key_projection, std=self.block_size ** -0.5)
        nn.init.normal_(self.value_projection, std=self.block_size ** -0.5)

    def attend(self, x, q, k, v, positions, visible):
        batch = torch.arange(k.size(0), device=k.device)
        query_length, length = q.size(1), k.size(1)
        ends, blocks, valid = _complete_blocks(positions, self.block_size)
        valid_block = valid[:, :, None, None, None]
        block_keys = torch.where(valid_block, k[batch[:, None, None], blocks], 0)
        block_values = torch.where(valid_block, v[batch[:, None, None], blocks], 0)
        keys = torch.einsum("rs,bmshd->bmrhd", self.key_projection.to(k.dtype), block_keys).flatten(1, 2)
        values = torch.einsum("rs,bmshd->bmrhd", self.value_projection.to(v.dtype), block_values).flatten(1, 2)
        query = torch.arange(length - query_length, length, device=k.device)
        query_start = query - positions[:, -query_length:] % self.block_size
        end_indices = ends.clamp_max(length - 1)[:, None, :].expand(-1, query_length, -1)
        block_visible = visible.gather(2, end_indices) & (ends[:, None, :] < query_start[:, :, None])
        compressed = block_visible.repeat_interleave(self.rank, dim=-1)
        local = visible & _same_segment(positions, query_length, self.block_size)
        return _dot_product(q, torch.cat((keys, k), dim=1), torch.cat((values, v), dim=1),
                            torch.cat((compressed, local), dim=-1))


class InfiniAttention(ReferenceAttention):
    """Local causal Softmax and ELU associative memory with delta updates (arXiv:2404.07143)."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.memory_gate = nn.Parameter(torch.empty(1, self.n_head))

    def reset_attention_parameters(self):
        nn.init.zeros_(self.memory_gate)

    def attend(self, x, q, k, v, positions, visible):
        batch_size, query_length, heads, dim = q.shape
        length = k.size(1)
        local = _dot_product(q, k, v, visible & _same_segment(positions, query_length, self.block_size))
        batch = torch.arange(batch_size, device=q.device)
        ends, blocks, valid = _complete_blocks(positions, self.block_size)
        end = ends.clamp_max(length - 1)
        doc_starts = ends - positions.gather(1, end)
        block_k = F.elu(k[batch[:, None, None], blocks].float()) + 1
        block_v = v[batch[:, None, None], blocks].float()
        mask = valid[:, :, None, None, None]
        block_k = torch.where(mask, block_k, 0).transpose(2, 3)
        block_v = torch.where(mask, block_v, 0).transpose(2, 3)
        offsets = torch.arange(self.block_size, device=q.device)
        next_queries = ends[:, :, None] + 1 + offsets - (length - query_length)
        inputs = q[batch[:, None, None], next_queries.clamp(0, query_length - 1)]
        features = (F.elu(inputs.float()) + 1).transpose(2, 3)
        memory = q.new_zeros((batch_size, heads, dim, dim), dtype=torch.float32)
        norm = q.new_zeros((batch_size, heads, dim, 1), dtype=torch.float32)
        memory_reads = []
        for group in range(ends.size(1)):
            if group:
                same_doc = (doc_starts[:, group] == doc_starts[:, group - 1])[:, None, None, None]
                memory = torch.where(same_doc, memory, 0)
                norm = torch.where(same_doc, norm, 0)
            keys = block_k[:, group]
            previous = (keys @ memory) / (keys @ norm).clamp_min(1e-6)
            memory = memory + keys.transpose(-2, -1) @ (block_v[:, group] - previous)
            norm = norm + keys.sum(dim=-2).unsqueeze(-1)
            read = features[:, group]
            memory_reads.append(((read @ memory) / (read @ norm).clamp_min(1e-6)).transpose(1, 2))
        reads = torch.stack(memory_reads, dim=1)

        query = torch.arange(length - query_length, length, device=q.device)
        local_positions = positions[:, -query_length:]
        query_start = query - local_positions % self.block_size
        prior = torch.searchsorted(ends.contiguous(), query_start.contiguous()) - 1
        slot = prior.clamp_min(0)
        same_doc = doc_starts.gather(1, slot) == query - local_positions
        memory_output = reads[batch[:, None], slot, local_positions % self.block_size]
        memory_output = torch.where(((prior >= 0) & same_doc)[:, :, None, None], memory_output, 0)
        mix = self.memory_gate.float().sigmoid().unsqueeze(-1)
        return torch.lerp(local.float(), memory_output, mix).to(q.dtype)


CLASSES = {
    "longnet": LongNetAttention,
    "bigbird": BigBirdAttention,
    "longformer": LongformerAttention,
    "reformer": ReformerAttention,
    "linformer": LinformerAttention,
    "infini": InfiniAttention,
}
