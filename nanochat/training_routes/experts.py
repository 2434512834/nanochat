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


def expert_widths(model):
    """Read projection widths from the actual routed and shared branches."""
    layer = next(block.mlp for block in model.transformer.h if isinstance(block.mlp, SparseExperts))
    routed = layer.experts[0].c_fc
    return {
        "router_input_dim": layer.router.in_features,
        "routed_input_dim": routed.in_features,
        "expert_hidden_dim": routed.out_features,
        "shared_expert_hidden_dim": None if layer.shared is None else layer.shared.c_fc.out_features,
    }


class SparseExperts(nn.Module):
    def __init__(self, config, make_ffn):
        super().__init__()
        self.router = nn.Linear(config.n_embd, config.experts, bias=False)
        self.total_experts = config.experts
        self.expert_start = 0
        self.sharded = False
        self.bias_rate = config.router_bias_rate
        self.pending_counts = None
        self.monitor = False
        self.record_eval_routes = False
        if self.bias_rate:
            self.register_buffer("route_bias", torch.zeros(config.experts))
        dim = config.expert_latent_dim or config.n_embd
        self.down = Linear(config.n_embd, dim, bias=False) if config.expert_latent_dim else nn.Identity()
        self.up = Linear(dim, config.n_embd, bias=False) if config.expert_latent_dim else nn.Identity()
        routed = replace(config, n_embd=dim, ffn_hidden_dim=config.expert_hidden_dim or
                         (4 * dim if config.expert_latent_dim else config.ffn_hidden_dim))
        self.experts = nn.ModuleList(make_ffn(routed) for _ in range(config.experts))
        shared_config = config
        if config.shared_expert_hidden_dim is not None:
            shared_config = replace(config, ffn_hidden_dim=config.shared_expert_hidden_dim)
        elif config.text_profile != "native":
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

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # Top-K has no tensor representation. Keep the runtime value alongside
        # PyTorch's own module metadata when a state dict carries provenance.
        if hasattr(destination, "_metadata"):
            destination._metadata[prefix[:-1]]["nanochat_expert_top_k"] = self.k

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
        logits = logits.float()
        # CUDA checks on device so routing remains capturable and avoids a host sync.
        finite = torch.isfinite(logits).all()
        if logits.device.type in ("cpu", "cuda"):
            torch._assert_async(finite, "MoE router logits must be finite")
        elif not bool(finite):
            raise RuntimeError("MoE router logits must be finite")
        probabilities = logits.softmax(-1)
        ranking = probabilities + self.route_bias if self.bias_rate else logits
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
                and tokens.dtype == torch.bfloat16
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
        # Top-1 needs the full probability to train the router. For top-k,
        # normalize only selected logits so unselected rows have exactly zero
        # main-loss gradient, even before adaptive optimizer scaling.
        if self.k == 1:
            weights = probabilities.gather(-1, indices)
        else:
            weights = logits.float().gather(-1, indices).softmax(-1)
        result = self.shared(flat) if self.shared is not None else None
        if self.shared_gate is not None:
            result = result * self.shared_gate(flat).sigmoid()
        # Bucket once, then combine all contributions in one scatter.
        assignments = indices.flatten()
        order = assignments.argsort(stable=True)
        counts = assignments.new_zeros(self.total_experts).scatter_add_(
            0, assignments, torch.ones_like(assignments))
        if ((self.bias_rate or getattr(self, "monitor", False)) and logits.requires_grad
                and (self.training or self.record_eval_routes)):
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
                     and weights.is_contiguous())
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
            routed = self.up(Combine.apply(output, order, weights)).to(flat.dtype)
            result = routed if result is None else result + routed.to(result.dtype)
        else:
            if result is None:
                result = torch.zeros_like(flat)
            weighted = weight_expert_output(output, weights.flatten().index_select(0, order)[:, None])
            if isinstance(self.up, nn.Identity):
                result = result.index_add(0, rows, weighted.to(result.dtype))
            else:
                mixed = output.new_zeros(len(flat), output.size(-1)).index_add(0, rows, weighted)
                result = result + self.up(mixed).to(result.dtype)
        if report:
            if not indices.numel():
                zero = logits.sum()
                return result.view_as(x), zero, zero
            load = counts / indices.numel()
            balance = self.total_experts * (load * probabilities.mean(0)).sum()
            # Differentiate the centered logsumexp. Adding a large common offset
            # inside logsumexp loses the normalizer in its backward on tied logits.
            peak = logits.detach().amax(-1)
            residual = (logits - peak[:, None]).logsumexp(-1)
            # Keep the square and its reduction wide until GPT applies the weight.
            if logits.device.type != "mps":
                peak = peak.double()
            z_loss = (peak + residual).square().mean()
            return result.view_as(x), balance, z_loss
        return result.view_as(x)


def weight_expert_output(values, weights):
    return values * weights.to(values.dtype)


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
        batch = batch.to(device)
        if (len(batch) and not expert.training and not torch.is_grad_enabled()
                and torch.are_deterministic_algorithms_enabled()):
            # Suffix routes change each expert's GEMM shape and rounding. Use
            # fixed-size tiles for deterministic inference without expanding
            # every expert to the full sequence length.
            # Pick the next 64-row boundary above the mean load, independent
            # of actual assignments. Bound padding for heavily skewed routes.
            tile = min(len(tokens), 2048, 64 * (1 + len(tokens) // (64 * len(experts))))
            for block in batch.split(tile):
                padded = block if len(block) == tile else nn.functional.pad(block, (0, 0, 0, tile - len(block)))
                outputs.append(expert(padded)[:len(block)].to(tokens.device))
        else:
            outputs.append(expert(batch).to(tokens.device))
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


def report_training_routing(model, step, print_fn):
    """Finish expert routing after an optimizer update and print periodic usage."""
    routing = finish_routing(model, report=step % 100 == 0)
    if routing:
        print_fn(f"Router usage at step {step}: {routing}")
    return routing


@torch.no_grad()
def finish_routing(model, *, discard=False, report=False):
    """Update selection offsets once per successful optimizer step, across data ranks."""
    import torch.distributed as dist

    pending = []
    for name, layer in model.named_modules():
        if not isinstance(layer, SparseExperts) or not (layer.bias_rate or getattr(layer, "monitor", False)):
            continue
        counts, layer.pending_counts = layer.pending_counts, None
        if discard or not (report or layer.bias_rate):
            continue
        # A rank with no backward pass still contributes every active layer
        # in model order, including all global experts of a sharded router.
        if counts is None:
            counts = layer.router.weight.new_zeros(layer.total_experts, dtype=torch.long)
        pending.append((name, layer, counts))
    if not pending:
        return {}

    # Only coalesce colocated routers. Preserve the original layer-by-layer
    # order for models spanning devices, without copying counters between them.
    distributed = dist.is_initialized()
    colocated = all(counts.device == pending[0][2].device for _, _, counts in pending)
    groups = (pending,) if colocated else ((entry,) for entry in pending)
    summary = {}
    for group in groups:
        counters = [counts for _, _, counts in group]
        if distributed or report:
            widths = [counts.numel() for counts in counters]
            packed = torch.cat(counters) if len(counters) > 1 else counters[0]
            if distributed:
                dist.all_reduce(packed)
            counters = packed.split(widths)
        ratios = []
        for (_, layer, _), counts in zip(group, counters, strict=True):
            load = counts.float()
            mean = load.mean()
            if layer.bias_rate:
                direction = (mean - load).sign()
                layer.route_bias.add_(direction - direction.mean(), alpha=layer.bias_rate).clamp_(-1., 1.)
            if report:
                ratios.append(load.max() / mean.clamp_min(1e-8))
        if report:
            # Two bulk reads per group. Keep exact int64 counts separate from
            # the original per-layer FP32 peak-to-mean calculation.
            peaks = torch.stack(ratios)
            host_counts = packed.cpu().split(widths)
            for (name, _, _), counts, peak in zip(group, host_counts, peaks.tolist(), strict=True):
                values = counts.tolist()
                summary[name] = dict(counts=values, unused=values.count(0), peak_to_mean=peak)
    return summary
