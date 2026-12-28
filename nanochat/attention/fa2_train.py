"""Base training FA2 paths. Import CUDA extensions only when selected."""
import torch

from nanochat.gpu_profiles.graph import GraphedTrainStep as GraphedTrainStep, graph_blocker as graph_blocker


def training_backend(config, device, dtype, requested):
    if requested:
        return requested
    if config.dsa_top_k is not None or config.qsa_budget is not None or config.attention_variant:
        return "sdpa"
    if torch.device(device).type == "cuda" and dtype == torch.bfloat16:
        return "fa2"
    return "sdpa"


def configure_training_layers(model, args):
    for block in model.transformer.h:
        block.attn.fa2_deterministic = bool(args.fa2_deterministic)
        block.attn.full_sequence_backend = args.full_sequence_backend


@torch.compiler.disable
def packed_offsets(starts):
    # Each row starts a new sequence, even if the document IDs repeat.
    offsets = starts.flatten().nonzero().flatten().int()
    return torch.cat((offsets, offsets.new_tensor([starts.numel()])))


@torch.compiler.disable
def packed_fa2(q, k, v, offsets, window_size, dropout_p=0.0, *, deterministic=False):
    from flash_attn import flash_attn_varlen_func
    t = q.size(1)
    out = flash_attn_varlen_func(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                                 offsets, offsets, t, t, dropout_p=dropout_p, causal=True, window_size=window_size,
                                 **({"deterministic": True} if deterministic else {}))
    return out.view_as(q)


def preflight_packed_fa2(model, device):
    """Exercise varlen forward/backward with unequal runs and a padded offset."""
    length = min(7, model.config.sequence_len)
    generator = torch.Generator(device=device).manual_seed(1731)
    windows = set()
    dtype = model.compute_dtype
    if length < 2:
        raise ValueError("FA2 packed preflight needs two input positions")
    for block, window in zip(model.transformer.h, model.window_sizes, strict=True):
        attn = block.attn
        deterministic = bool(attn.fa2_deterministic)
        signature = (window, deterministic, attn.n_head, attn.n_kv_head, attn.head_dim)
        if signature in windows:
            continue
        windows.add(signature)
        with torch.inference_mode(False), torch.enable_grad():
            q, k, v = (torch.randn(2, length, heads, attn.head_dim, device=device, dtype=dtype,
                                  generator=generator, requires_grad=True)
                       for heads in (attn.n_head, attn.n_kv_head, attn.n_kv_head))
            positions = torch.arange(length, device=device)
            # Equal document labels in different rows are independent.
            starts = torch.stack((positions == 0, (positions == 0) | (positions == 1)))
            offsets = packed_offsets(starts)
            offsets = torch.cat((offsets, offsets[-1:]))
            out = packed_fa2(q, k, v, offsets, window, deterministic=deterministic)
            grads = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
            if not all(t.isfinite().all().item() for t in (out, *grads)):
                raise ValueError("FA2 varlen preflight produced a nonfinite output or gradient")
            altered = v.detach().clone()
            altered[0].add_(1)
            altered[1, 1:].sub_(1)
            peer = packed_fa2(q.detach(), k.detach(), altered, offsets, window, deterministic=deterministic)
            if not torch.equal(out[1, :1], peer[1, :1]):
                raise ValueError("FA2 varlen preflight found cross-document leakage")
    return len(windows)


