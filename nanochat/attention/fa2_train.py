"""Base training FA2 paths. Import CUDA extensions only when selected."""
import torch

from nanochat.gpu_profiles.graph import GraphedTrainStep as GraphedTrainStep, graph_blocker as graph_blocker


def training_backend(config, device, dtype, requested):
    if requested:
        return requested
    if config.dsa_top_k is not None or config.qsa_budget is not None or config.attention_variant:
        return "sdpa"
    if torch.device(device).type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return "fa2"
    return "sdpa"


def validate_mode(config, backend, mode, stride, independent, fp8=False):
    if mode == "full":
        return
    if backend != "fa2" or config.use_mla or config.attention_variant or config.dsa_top_k or config.qsa_budget:
        raise ValueError("Segmented FA2 requires the fa2 backend and MHA/GQA")
    if independent:
        raise ValueError("Segmented FA2 needs continuous sequences (--no-independent-documents). "
                         "Keep --fa2-mode full for isolated packed documents.")
    if "S" in config.window_pattern.upper() or stride < 1:
        raise ValueError("Segmented FA2 requires full windows and a positive --fa2-chunk-size")
    if mode == "merged-graph":
        if config.n_embd // config.n_head % 8:
            raise ValueError("Merged FA2 requires head_dim divisible by 8")
        if fp8:
            raise ValueError("Merged graphs require non-FP8 training")
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward, _wrapped_flash_attn_backward
        if not callable(_wrapped_flash_attn_forward) or not callable(_wrapped_flash_attn_backward):
            raise RuntimeError("Missing FA2 forward/backward bindings")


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


def segmented_fa2(q, k, v, mode, stride, dropout_p=0.0):
    if mode == "merged-graph":
        if dropout_p:
            raise ValueError('merged-graph FA2 does not support attention dropout')
        return PrefixForward.apply(q, k, v, stride)
    from flash_attn import flash_attn_func
    return torch.cat([flash_attn_func(q[:, i:i+stride], k[:, :i+stride], v[:, :i+stride], dropout_p=dropout_p, causal=True)
                      for i in range(0, q.size(1), stride)], dim=1)


class PrefixForward(torch.autograd.Function):
    """No dropout, unrestricted causal attention, aligned heads. One full backward."""
    @staticmethod
    def forward(ctx, q, k, v, stride):
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward
        outputs, stats = [], []
        scale = q.size(-1) ** -0.5
        for start in range(0, q.size(1), stride):
            end = start + stride
            y, lse, _, rng = _wrapped_flash_attn_forward(
                q[:, start:end], k[:, :end], v[:, :end], 0., scale, True, -1, -1, 0., None, False)
            outputs.append(y)
            stats.append(lse)
        out = torch.cat(outputs, 1)
        ctx.save_for_backward(q, k, v, out, torch.cat(stats, -1), rng)
        return out

    @staticmethod
    def backward(ctx, dy):
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_backward
        q, k, v, out, lse, rng = ctx.saved_tensors
        dq, dk, dv = [torch.empty_like(x) for x in (q, k, v)]
        _wrapped_flash_attn_backward(dy.contiguous(), q, k, v, out, lse, dq, dk, dv,
                                     0., q.size(-1) ** -0.5, True, -1, -1, 0., None, False, rng_state=rng)
        return dq, dk, dv, None
