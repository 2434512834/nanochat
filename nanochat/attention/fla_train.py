"""Optional full-sequence training operators from fla-core 0.6.2."""
import torch


def fla_delta(raw, log_decay, beta, taps, keep=None, *, output_gate=None):
    from fla.modules.causal_conv1d import causal_conv1d
    from fla.ops.gated_delta_product import chunk_gated_delta_product
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.kda import chunk_kda

    b, t, updates, heads = beta.shape
    dim = raw.size(-1) // ((1 + 2 * updates) * heads)
    offsets = None
    if keep is not None:
        starts = ~keep
        starts[:, 0] = True
        offsets = starts.flatten().nonzero().flatten().int()
        offsets = torch.cat((offsets, offsets.new_tensor([b * t])))
        raw = raw.reshape(1, b * t, -1)
    batch, length = raw.shape[:2]
    filtered, _ = causal_conv1d(raw, weight=taps.to(raw.dtype), activation="silu", cu_seqlens=offsets)
    features = filtered.view(batch, length, 1 + 2 * updates, heads, dim)
    q = features[:, :, 0].contiguous()
    k = features[:, :, 1::2].reshape(batch, length * updates, heads, dim).contiguous()
    v = features[:, :, 2::2].reshape_as(k).contiguous()
    beta = beta.reshape(batch, length * updates, heads).contiguous()
    gate = log_decay.reshape(batch, length, heads, -1)
    kwargs = dict(use_qk_l2norm_in_kernel=True, cu_seqlens=offsets)
    if updates > 1:
        y, _ = chunk_gated_delta_product(q, k, v, gate.squeeze(-1), beta, updates, **kwargs)
    elif gate.size(-1) > 1:
        y, _ = chunk_kda(q, k, v, gate, beta, disable_recompute=output_gate is not None, **kwargs)
    else:
        y, _ = chunk_gated_delta_rule(q, k, v, gate.squeeze(-1), beta,
                                     disable_recompute=output_gate is not None, **kwargs)
    y = y.reshape(b, t, heads, dim)
    if output_gate is not None:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated
        return rms_norm_gated(y, output_gate.view_as(y), None, None, activation="swish", eps=1e-6)
    return y.float()
