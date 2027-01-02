"""Causal block routing and hierarchical attention with standard KV."""

import math
from importlib.util import find_spec

import torch
from torch import nn
from torch.nn import functional as F

from .dense import Linear
from .reference import ReferenceAttention
from .selection import stable_indices


TRITON_AVAILABLE = find_spec("triton") is not None


def _complete_ends(positions, width):
    length = positions.size(1)
    columns = torch.arange(length, device=positions.device)
    ends = torch.where((positions + 1).remainder(width) == 0, columns, length)
    # Each document can contribute at most floor(doc_length / width) blocks.
    return ends.topk(length // width, largest=False, sorted=True).values


def _for_keys(values, ids):
    batch = torch.arange(values.size(0), device=values.device)[:, None, None]
    return values[batch, ids]


def _block_tokens(tensor, positions, ends, width):
    length = positions.size(1)
    relative = torch.arange(1 - width, 1, device=positions.device)
    ids = ends[..., None] + relative
    local_end = positions.gather(1, ends.clamp_max(length - 1))
    valid = (ends[..., None] < length) & (local_end[..., None] + relative >= 0)
    tokens = _for_keys(tensor, ids.clamp(0, length - 1))
    return tokens.masked_fill(~valid[..., None, None], 0), valid


def _end_visible(visible, ends):
    length = visible.size(-1)
    column = ends[:, None].expand(-1, visible.size(1), -1)
    return visible.gather(-1, column.clamp_max(length - 1)) & (column < length)


def _own_block(positions, queries, width):
    return positions[:, None].div(width, rounding_mode="floor") == queries[..., None].div(
        width, rounding_mode="floor")


def _block_end_per_key(positions, width):
    columns = torch.arange(positions.size(1), device=positions.device)
    return (columns + width - 1 - positions.remainder(width)).clamp_max(positions.size(1))


@torch.no_grad()
def _select(scores, allowed, count):
    masked = scores.masked_fill(~allowed[:, None], -torch.inf)
    chosen = stable_indices(masked, min(count, scores.size(-1)))
    selected = allowed[:, None].expand_as(scores).gather(-1, chosen)
    return chosen, selected


def _selected_tokens(scores, allowed, ends, key_ends, count):
    chosen, selected = _select(scores, allowed, count)
    columns = ends[:, None, None].expand_as(scores).gather(-1, chosen)
    key_count = key_ends.size(-1)
    mask = torch.zeros((*scores.shape[:-1], key_count + 1), dtype=torch.bool, device=scores.device)
    mask.scatter_(-1, columns, selected)
    return mask.gather(-1, key_ends[:, None, None].expand(*scores.shape[:-1], -1))


def _head_expand(tensor, heads):
    groups = tensor.size(2)
    return tensor if heads == groups else tensor.repeat_interleave(heads // groups, dim=2)


def _scores(q, k):
    query = q.transpose(1, 2).float()
    keys = _head_expand(k, query.size(1)).permute(0, 2, 3, 1).float()
    return (query @ keys) * (q.size(-1) ** -0.5)


def _probabilities(scores, visible):
    # Empty branches are normal before the first full block. Use zero weights
    # while preserving gradients through parameters of the inactive branch.
    masked = scores.masked_fill(~visible, -torch.inf)
    masked = masked.masked_fill(~visible.any(-1, keepdim=True), 0)
    return masked.softmax(-1).masked_fill(~visible, 0)


def _read(probabilities, v):
    values = _head_expand(v, probabilities.size(1)).transpose(1, 2).float()
    return (probabilities @ values).transpose(1, 2)


def _attention(q, k, v, visible, bias=None):
    scores = _scores(q, k)
    if bias is not None:
        scores = scores + bias
    return _read(_probabilities(scores, visible), v)


def _causal_rows(q, k):
    return torch.arange(k.size(1) - q.size(1), k.size(1), device=q.device)


def _causal_mask(q, k):
    columns = torch.arange(k.size(1), device=q.device)
    return (columns <= _causal_rows(q, k)[:, None]).expand(q.size(0), -1, -1)


def _indexed_supported(q, k, slots):
    # The indexed kernel is useful when whole-sequence reads are substantially
    # sparser than a dense matmul. Small chunks and wide routes use the reference.
    return (TRITON_AVAILABLE and q.is_cuda and torch.version.hip is None and q.dtype in (torch.float32, torch.bfloat16)
            and q.size(1) >= 1024 and 0 < slots <= min(256, k.size(1) // 8)
            and q.size(3) <= 256 and q.size(2) <= 16 * k.size(2)
            and max(q.numel(), k.numel(), q.size(0) * q.size(1) * q.size(2) * slots) < 2**31
            and not (torch.is_grad_enabled() and torch.are_deterministic_algorithms_enabled())
            and torch.cuda.get_device_capability(q.device)[0] >= 8)


def _block_indices(scores, allowed, ends, count, width):
    chosen, live = _select(scores, allowed, count)
    chosen, live = chosen.transpose(1, 2), live.transpose(1, 2)
    selected_ends = ends[:, None, None].expand(*chosen.shape[:-1], -1).gather(-1, chosen)
    offsets = torch.arange(1 - width, 1, device=ends.device, dtype=torch.int32)
    ids = selected_ends.to(torch.int32)[..., None] + offsets
    return ids.flatten(-2), live[..., None].expand_as(ids).flatten(-2)


def _indexed_read(q, k, v, ids, live, visible):
    from .qsa_triton import triton_attention

    if visible is not None:
        support = visible[:, :, None].expand(-1, -1, ids.size(2), -1)
        live = live & support.gather(-1, ids.clamp(0, k.size(1) - 1).long())
    bias = torch.zeros_like(ids, dtype=torch.float32).masked_fill_(~live, -torch.inf)
    return triton_attention(q, k, v, ids, bias).float()


class BlockSparseAttention(ReferenceAttention):
    def attention_layout(self, x, offset, document_mask):
        if document_mask is not None:
            return super().attention_layout(x, offset, document_mask)
        # An unpacked causal prefix needs no quadratic visibility tensor.
        return torch.arange(offset + x.size(1), device=x.device).expand(x.size(0), -1), None

    def visible_ends(self, q, k, visible, ends):
        if visible is not None:
            return _end_visible(visible, ends)
        return ends[:, None] <= _causal_rows(q, k)[:, None]


class MoBA(BlockSparseAttention):
    """Route by mean keys and reserve the current block (arXiv:2502.13189)."""

    def attend(self, x, q, k, v, positions, visible):
        width = self.block_size
        ends = _complete_ends(positions, width)
        tokens, _ = _block_tokens(k, positions, ends, width)
        means = tokens.float().mean(dim=2)
        end_positions = positions.gather(1, ends.clamp_max(k.size(1) - 1))

        rows = positions[:, -q.size(1):]
        within = rows.remainder(width)
        prior = end_positions[:, None] < (rows - within)[..., None]
        allowed = prior & self.visible_ends(q, k, visible, ends)
        scores = _scores(q, means)
        if _indexed_supported(q, k, (min(self.budget - 1, ends.size(1)) + 1) * width):
            ids, live = _block_indices(scores, allowed, ends, self.budget - 1, width)
            offsets = torch.arange(width, device=q.device, dtype=torch.int32)
            current = (_causal_rows(q, k) - within).to(torch.int32)[..., None] + offsets
            current = current[:, :, None].expand(-1, -1, q.size(2), -1)
            current_live = (offsets <= within[..., None])[:, :, None].expand_as(current)
            return _indexed_read(q, k, v, torch.cat((ids, current), -1),
                                 torch.cat((live, current_live), -1), visible)
        if visible is None:
            visible = _causal_mask(q, k)
        current = _own_block(positions, rows, width)
        key_ends = _block_end_per_key(positions, width)
        route = _selected_tokens(scores, allowed, ends, key_ends, self.budget - 1)
        return _attention(q, k, v, visible[:, None] & (current[:, None] | route))


class NativeSparseAttention(BlockSparseAttention):
    """Gate separate compressed, selected and local reads (arXiv:2502.11089)."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        dim = self.head_dim
        self.compress_k = Linear(self.block_size * dim, dim, bias=False)
        self.compress_v = Linear(self.block_size * dim, dim, bias=False)
        self.local_k = Linear(dim, dim, bias=False)
        self.local_v = Linear(dim, dim, bias=False)
        self.branch_gate = Linear(config.n_embd, 3 * self.n_head, bias=False)

    def attend(self, x, q, k, v, positions, visible):
        # NSA permits matching compression and selection strides. That form
        # gives each completed block a directly reusable compression score.
        ends = _complete_ends(positions, self.block_size)
        k_blocks, _ = _block_tokens(k, positions, ends, self.block_size)
        v_blocks, _ = _block_tokens(v, positions, ends, self.block_size)
        compressed_k = F.silu(self.compress_k(k_blocks.transpose(2, 3).flatten(3)))
        compressed_v = F.silu(self.compress_v(v_blocks.transpose(2, 3).flatten(3)))
        local_k, local_v = self.local_k(k), self.local_v(v)
        gates = self.branch_gate(x).view(*x.shape[:2], self.n_head, 3).float().sigmoid()

        allowed = self.visible_ends(q, k, visible, ends)
        probabilities = _probabilities(_scores(q, compressed_k), allowed[:, None])
        compression = _read(probabilities, compressed_v)
        groups = probabilities.unflatten(1, (k.size(2), -1)).sum(dim=2)
        slots = min(self.budget, ends.size(1)) * self.block_size
        if slots and _indexed_supported(q, k, max(slots, self.local_window + 1)):
            ids, live = _block_indices(groups, allowed, ends, self.budget, self.block_size)
            selection = _indexed_read(q, k, v, ids, live, visible)
            offsets = torch.arange(-self.local_window, 1, device=q.device, dtype=torch.int32)
            local_ids = _causal_rows(q, k).to(torch.int32)[:, None] + offsets
            local_ids = local_ids[None, :, None].expand(q.size(0), -1, -1, -1)
            local = _indexed_read(q, local_k, local_v, local_ids, local_ids >= 0, visible)
        else:
            if visible is None:
                visible = _causal_mask(q, k)
            key_ends = _block_end_per_key(positions, self.block_size)
            route = _selected_tokens(groups, allowed, ends, key_ends, self.budget)
            route = route.repeat_interleave(q.size(2) // k.size(2), dim=1)
            selection = _attention(q, k, v, visible[:, None] & route)
            rows = positions[:, -q.size(1):]
            nearby = positions[:, None] >= rows[..., None] - self.local_window
            local = _attention(q, local_k, local_v, (visible & nearby)[:, None])
        gc, gs, gl = gates.split(1, dim=-1)
        return gc * compression + gs * selection + gl * local


class MiniMaxSparseAttention(ReferenceAttention):
    """Group block maxima and LM-supervised index output (arXiv:2606.13392)."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        index_dim = min(16, self.head_dim)
        self.index_q = Linear(config.n_embd, self.n_kv_head * index_dim, bias=False)
        self.index_k = Linear(self.head_dim, index_dim, bias=False)
        self.index_v = Linear(self.head_dim, self.head_dim, bias=False)
        self.index_output = Linear(config.n_embd, config.n_embd, bias=False)

    def attend(self, x, q, k, v, positions, visible):
        width = self.block_size
        ends = _complete_ends(positions, width)
        key_ends = _block_end_per_key(positions, width)
        end_positions = positions.gather(1, ends.clamp_max(k.size(1) - 1))
        count = ends.size(-1)
        # The extra bucket absorbs incomplete trailing blocks in each document.
        search = torch.searchsorted(ends, key_ends.contiguous())
        found = F.pad(ends, (0, 1), value=-1).gather(1, search) == key_ends
        slots = torch.where(found, search, count)
        iq = self.index_q(x).unflatten(-1, (k.size(2), -1))
        ik = self.index_k(k.mean(dim=2, keepdim=True))
        iv = self.index_v(v)
        group_size = q.size(2) // k.size(2)

        rows = positions[:, -q.size(1):]
        index_scores = _scores(iq, ik)
        block_scores = index_scores.new_full((*index_scores.shape[:-1], count + 1), -torch.inf)
        block_scores = block_scores.scatter_reduce(
            -1, slots[:, None, None].expand_as(index_scores),
            index_scores.masked_fill(~visible[:, None], -torch.inf), reduce="amax",
        )[..., :count]
        prior = end_positions[:, None] < rows[..., None] - rows.remainder(width)[..., None]
        allowed = prior & _end_visible(visible, ends)
        route = _selected_tokens(block_scores, allowed, ends, key_ends, self.budget - 1)
        support = visible[:, None] & (_own_block(positions, rows, width)[:, None] | route)
        main = _attention(q, k, v, support.repeat_interleave(group_size, dim=1))
        index = _read(_probabilities(index_scores, support), iv)
        index = _head_expand(index, self.n_head).flatten(-2).to(x.dtype)
        return main + self.index_output(index).view_as(main)


class DeepSeekV4Attention(ReferenceAttention):
    """Alternate CSA and HCA with a shared local window (arXiv:2606.19348)."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.heavily_compressed = layer_idx % 2 == 1
        self.stride = self.block_size * (4 if self.heavily_compressed else 1)
        self.pool_width = self.stride if self.heavily_compressed else 2 * self.stride
        self.pool_gate = Linear(self.head_dim, self.head_dim, bias=False)
        self.pool_position = nn.Parameter(torch.zeros(self.pool_width, self.head_dim))

    def reset_attention_parameters(self):
        nn.init.zeros_(self.pool_position)

    def attend(self, x, q, k, v, positions, visible):
        # Reuse the common raw KV cache, combining its projections into the
        # shared MQA representation read by both compressed and local streams.
        shared_kv = (k.float().mean(dim=2, keepdim=True) + v.float().mean(dim=2, keepdim=True)) * 0.5
        ends = _complete_ends(positions, self.stride)
        blocks, valid_tokens = _block_tokens(shared_kv, positions, ends, self.pool_width)
        pool_scores = self.pool_gate(blocks).squeeze(-2) + self.pool_position[None, None]
        pool_weights = _probabilities(pool_scores.transpose(-2, -1), valid_tokens[:, :, None])
        pooled = (pool_weights.transpose(-2, -1) * blocks.squeeze(-2)).sum(dim=2).unsqueeze(2)
        all_values = torch.cat((pooled, shared_kv), dim=1)

        rows = positions[:, -q.size(1):]
        history = _end_visible(visible, ends)
        pooled_scores = _scores(q, pooled)
        if not self.heavily_compressed:
            # The reference uses shared main-q scores for its index;
            # pooled values still receive gradients via the main softmax.
            chosen, selected = _select(pooled_scores.relu().sum(dim=1, keepdim=True),
                                       history, self.budget)
            history = torch.zeros_like(history).scatter(-1, chosen[:, 0], selected[:, 0])
        local = visible & (positions[:, None] >= rows[..., None] - self.local_window)
        support = torch.cat((history, local), dim=-1)[:, None]
        scores = torch.cat((pooled_scores, _scores(q, shared_kv)), dim=-1)
        return _read(_probabilities(scores, support), all_values)


class HierarchicalAttention(ReferenceAttention):
    """Causal diagonal and coarsened dyadic sibling blocks (arXiv:2107.11906)."""

    def attend(self, x, q, k, v, positions, visible):
        keys, values = [k.float()], [v.float()]
        levels = []
        shrink = 1
        while self.block_size * shrink < k.size(1):
            width = self.block_size * shrink
            ends = _complete_ends(positions, shrink)
            end_positions = positions.gather(1, ends.clamp_max(k.size(1) - 1))
            levels.append((width, ends, end_positions))
            # The finest sibling and diagonal block share the original KV.
            if shrink > 1:
                key_blocks, _ = _block_tokens(k, positions, ends, shrink)
                value_blocks, _ = _block_tokens(v, positions, ends, shrink)
                keys.append(key_blocks.float().mean(dim=2))
                values.append(value_blocks.float().mean(dim=2))
            shrink *= 2
        keys, values = torch.cat(keys, dim=1), torch.cat(values, dim=1)
        # The coarse value is averaged. Add log(group size) to the logit so
        # each summary has the denominator mass of the represented tokens.
        bias = keys.new_zeros(keys.size(1))
        left = k.size(1)
        for width, ends, _ in levels[1:]:
            right = left + ends.size(1)
            bias[left:right] = math.log(width // self.block_size)
            left = right

        rows = positions[:, -q.size(1):]
        support = [visible & _own_block(positions, rows, self.block_size)]
        for width, ends, end_positions in levels:
            block_id = rows.div(width, rounding_mode="floor")[..., None]
            prior_sibling = (block_id.remainder(2) == 1) & (
                end_positions[:, None].div(width, rounding_mode="floor") == block_id - 1
            )
            present = prior_sibling & _end_visible(visible, ends)
            if width == self.block_size:
                support[0] = support[0] | present
            else:
                support.append(present)
        return _attention(q, keys, values, torch.cat(support, dim=-1)[:, None], bias)


CLASSES = {
    "moba": MoBA,
    "nsa": NativeSparseAttention,
    "msa": MiniMaxSparseAttention,
    "csa+hca+swa": DeepSeekV4Attention,
    "h-transformer": HierarchicalAttention,
}
