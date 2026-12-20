"""Sorted top-k routing, optional latent FFNs and contiguous expert ownership."""
from dataclasses import replace
from importlib.util import find_spec
import os

from nanochat.attention_common import Linear
import torch
from torch import nn


def build_ffn(config, make_ffn, layer_idx=0):
    if not config.experts or layer_idx < config.first_dense_layers:
        return make_ffn(config)
    return SparseExperts(config, make_ffn)


class SparseExperts(nn.Module):
    def __init__(self, config, make_ffn):
        super().__init__()
        self.router = nn.Linear(config.n_embd, config.experts, bias=False)
        self.total_experts = config.experts
        self.sharded = False
        self.bias_rate = config.router_bias_rate
        self.pending_counts = None
        self.monitor = False
        if self.bias_rate:
            self.register_buffer("route_bias", torch.zeros(config.experts))
        dim = config.expert_latent_dim or config.n_embd
        self.down = Linear(config.n_embd, dim, bias=False) if config.expert_latent_dim else nn.Identity()
        self.up = Linear(dim, config.n_embd, bias=False) if config.expert_latent_dim else nn.Identity()
        routed = replace(config, n_embd=dim, ffn_hidden_dim=config.expert_hidden_dim or
                         (4 * dim if config.expert_latent_dim else config.ffn_hidden_dim))
        self.experts = nn.ModuleList(make_ffn(routed) for _ in range(config.experts))
        shared_config = config
        if config.text_profile != "native":
            shared_width = config.expert_hidden_dim or config.ffn_hidden_dim or 4 * config.n_embd
            count = 2 if config.text_profile == "kimi-pro" else 1
            shared_config = replace(config, ffn_hidden_dim=count * shared_width)
        self.shared = make_ffn(shared_config) if config.shared_expert else None
        self.shared_gate = (Linear(config.n_embd, 1, bias=False)
                            if self.shared is not None and config.text_profile == "qwen4" else None)
        self.k = config.expert_top_k
        self.gemm_tile = None
        self.fused = os.getenv("NANOCHAT_MOE_FUSED", "1") != "0"
        self.grouped = (os.getenv("NANOCHAT_MOE_GROUPED", "1") != "0"
                        and find_spec("triton") is not None and 1 < config.experts <= 16
                        and dim % 64 == 0 and self.experts[0].c_fc.out_features % 64 == 0)

    def init_router(self, scale):
        nn.init.uniform_(self.router.weight, -scale, scale)
        if self.shared_gate is not None:
            nn.init.uniform_(self.shared_gate.weight, -scale, scale)
        if self.bias_rate:
            nn.init.zeros_(self.route_bias)
        for proj in (self.down, self.up):
            if isinstance(proj, nn.Linear):
                nn.init.xavier_uniform_(proj.weight)

    def select(self, logits):
        probabilities = logits.float().softmax(-1)
        ranking = probabilities + self.route_bias if self.bias_rate else probabilities
        indices = ranking.topk(self.k, dim=-1).indices
        return probabilities, indices

    def _record(self, grad, counts):
        # Count only committed backward traversals, not validation or forward recomputations.
        if self.pending_counts is None:
            self.pending_counts = counts.clone()
        else:
            self.pending_counts.add_(counts)
        return grad

    def _can_group(self, tokens):
        if not (self.grouped and self.training and tokens.is_cuda and torch.version.cuda
                and tokens.dtype in (torch.float16, torch.bfloat16)
                and 0 < tokens.numel() < 2**31
                and len(tokens) * self.experts[0].c_fc.out_features < 2**31
                and torch.cuda.get_device_capability(tokens.device)[0] >= 8):
            return False
        # Calling the kernel directly would bypass FP8 or other custom projections.
        return all(type(proj) is Linear and proj.weight.device == tokens.device
                   and proj.weight.is_contiguous() and proj.weight.numel() < 2**31
                   for expert in self.experts for proj in expert.children())

    def forward(self, x, report=False):
        flat = x.flatten(0, -2)
        logits = self.router(flat.float())
        probabilities, indices = self.select(logits)
        weights = probabilities.gather(-1, indices)
        # Keep the router derivative for top-1 dispatch.
        if self.k > 1:
            weights = logits.float().gather(-1, indices).softmax(-1) if self.bias_rate else weights / weights.sum(-1, keepdim=True)
        result = self.shared(flat) if self.shared is not None else None
        if self.shared_gate is not None:
            result = result * self.shared_gate(flat).sigmoid()
        # Bucket once, then combine all contributions in one scatter.
        assignments = indices.flatten()
        order = assignments.argsort(stable=True)
        counts = assignments.new_zeros(self.total_experts).scatter_add_(
            0, assignments, torch.ones_like(assignments))
        if (self.bias_rate or getattr(self, "monitor", False)) and self.training and logits.requires_grad:
            logits.register_hook(lambda grad: self._record(grad, counts))
        rows = order // self.k
        sorted_tokens = self.down(flat).index_select(0, rows)
        fused = False
        if self.sharded or (getattr(self, "cross_rank", False) and torch.is_grad_enabled()):
            if self.training and getattr(self, "require_grouped", False):
                raise RuntimeError("--grouped-gemm=on cannot use cross-rank dispatch")
            output = dispatch_ranks(self.experts, sorted_tokens, counts)
        elif self._can_group(sorted_tokens):
            from .grouped_linear import grouped_dispatch
            fused = (self.fused and self.k <= 2 and sorted_tokens.size(1) <= 8192
                     and result is None and weights.is_contiguous())
            if getattr(self, "require_fusion", False) and not fused:
                raise RuntimeError("--moe-fusion=on cannot use unfused expert combination")
            output = grouped_dispatch(self.experts, sorted_tokens, counts, fused, self.gemm_tile)
        else:
            if self.training and getattr(self, "require_grouped", False):
                raise RuntimeError("--grouped-gemm=on cannot fall back to local dispatch")
            output = local_dispatch(self.experts, sorted_tokens, counts.tolist(),
                                    skip_empty=getattr(self, "skip_empty_inference", False))
        if fused:
            from .moe_fusion import Combine
            result = self.up(Combine.apply(output, order, weights)).to(flat.dtype)
        else:
            if result is None:
                result = torch.zeros_like(flat)
            weighted = output * weights.flatten().index_select(0, order)[:, None].to(output.dtype)
            if isinstance(self.up, nn.Identity):
                result = result.index_add(0, rows, weighted.to(result.dtype))
            else:
                mixed = output.new_zeros(len(flat), output.size(-1)).index_add(0, rows, weighted)
                result = result + self.up(mixed).to(result.dtype)
        if report:
            load = counts / indices.numel()
            balance = self.total_experts * (load * probabilities.mean(0)).sum()
            z_loss = logits.logsumexp(-1).square().mean()
            return result.view_as(x), balance, z_loss
        return result.view_as(x)


def local_dispatch(experts, tokens, sizes, *, skip_empty=False):
    outputs = []
    skip_empty = skip_empty and not torch.is_grad_enabled()
    for expert, batch in zip(experts, tokens.split(sizes), strict=True):
        if skip_empty and batch.size(0) == 0:
            continue
        storage = next(expert.parameters(), None)
        if storage is None:
            storage = next(expert.buffers())
        device = storage.device
        outputs.append(expert(batch.to(device)).to(tokens.device))
    if not outputs:
        return tokens.new_empty((0, experts[0].c_proj.out_features))
    return torch.cat(outputs)


def dispatch_ranks(experts, tokens, counts):
    """Contiguous expert ownership. Reverse exchange restores sorted token order."""
    import torch.distributed as dist
    from torch.distributed.nn.functional import all_to_all_single

    world, rank = dist.get_world_size(), dist.get_rank()
    width = counts.numel() // world
    if width * world != counts.numel() or len(experts) not in (width, counts.numel()):
        raise ValueError("Inconsistent rank and expert counts")
    incoming = torch.empty_like(counts)
    dist.all_to_all_single(incoming, counts)
    # Exchange counts entirely on device and synchronize just once for split lists.
    by_source = incoming.view(world, width)
    splits = torch.cat((counts.view(world, width).sum(1), by_source.sum(1), by_source.sum(0))).tolist()
    send, recv, sizes = splits[:world], splits[world:2*world], splits[2*world:]
    buf = tokens.new_empty(sum(recv), tokens.size(1))
    remote = all_to_all_single(buf, tokens, recv, send)
    # Source-major segments -> expert-major batches -> source-major segments.
    local = experts if len(experts) == width else experts[rank*width:(rank+1)*width]
    if width == 1 or world == 1:
        output = local_dispatch(local, remote, sizes)
    else:
        # Each source already sorted its routes. Translate whole segment offsets
        # using prefix sums instead of sorting one expert id per received token.
        packed = by_source.T.contiguous().view(-1)
        ends = packed.cumsum(0).view(width, world).T.reshape(-1)
        offsets = ends - incoming.cumsum(0)
        positions = torch.arange(sum(recv), device=tokens.device)
        inverse = positions + offsets.repeat_interleave(incoming, output_size=sum(recv))
        perm = torch.empty_like(inverse).scatter_(0, inverse, positions)
        grouped = local_dispatch(local, remote.index_select(0, perm), sizes)
        output = grouped.index_select(0, inverse)
    return all_to_all_single(torch.empty_like(tokens), output.contiguous(), send, recv)


@torch.no_grad()
def finish_routing(model, *, discard=False, report=False):
    """Update selection offsets once per successful optimizer step, across data ranks."""
    import torch.distributed as dist

    summary = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, SparseExperts) or not (layer.bias_rate or getattr(layer, "monitor", False)):
            continue
        counts, layer.pending_counts = layer.pending_counts, None
        if discard or not (report or layer.bias_rate):
            continue
        if counts is None:
            counts = layer.router.weight.new_zeros(layer.total_experts, dtype=torch.long)
        if dist.is_initialized():
            dist.all_reduce(counts)
        load = counts.float()
        if layer.bias_rate:
            direction = (load.mean() - load).sign()
            layer.route_bias.add_(direction - direction.mean(), alpha=layer.bias_rate).clamp_(-1., 1.)
        if report:
            summary[name] = dict(counts=counts.tolist(), unused=int((counts == 0).sum()),
                                 peak_to_mean=float(load.max()/load.mean().clamp_min(1e-8)))
    return summary
