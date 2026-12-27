"""Optional full-sequence training operators from fla-core 0.6.2."""
import torch

from .fa2_train import packed_offsets


def fla_delta(raw, log_decay, beta, taps, keep=None, *, offsets=None, output_gate=None, save_product=False,
              kda_chunk_size=64, kda_recompute=None, kda_pack_qkv=False):
    from fla.modules.causal_conv1d import causal_conv1d
    from fla.ops.gated_delta_product import chunk_gated_delta_product
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.kda import chunk_kda

    b, t, updates, heads = beta.shape
    dim = raw.size(-1) // ((1 + 2 * updates) * heads)
    if offsets is None and keep is not None:
        starts = ~keep
        starts[:, 0] = True
        offsets = packed_offsets(starts)
    if offsets is not None:
        raw = raw.reshape(1, b * t, -1)
    batch, length = raw.shape[:2]
    filtered, _ = causal_conv1d(raw, weight=taps.to(raw.dtype), activation="silu", cu_seqlens=offsets)
    features = filtered.view(batch, length, 1 + 2 * updates, heads, dim)
    if kda_pack_qkv and updates == 1:
        # One layout transform produces three contiguous inputs for FLA.
        q, k, v = features.permute(2, 0, 1, 3, 4).contiguous().unbind(0)
    else:
        q = features[:, :, 0].contiguous()
        k = features[:, :, 1::2].reshape(batch, length * updates, heads, dim).contiguous()
        v = features[:, :, 2::2].reshape_as(k).contiguous()
    beta = beta.reshape(batch, length * updates, heads).contiguous()
    gate = log_decay.reshape(batch, length, heads, -1)
    kwargs = dict(use_qk_l2norm_in_kernel=True, cu_seqlens=offsets)
    if save_product and updates == 3 and offsets is None:
        # Apply decay before the first write and read only after the third.
        padded_q = torch.nn.functional.pad(q.unsqueeze(2), (0, 0, 0, 0, updates - 1, 0))
        padded_gate = torch.nn.functional.pad(gate.squeeze(-1).unsqueeze(2), (0, 0, 0, updates - 1))
        all_y, _ = chunk_gated_delta_rule(
            padded_q.flatten(1, 2), k, v, padded_gate.flatten(1, 2), beta,
            disable_recompute=True, **kwargs)
        y = all_y[:, updates-1::updates]
    elif updates > 1:
        y, _ = chunk_gated_delta_product(q, k, v, gate.squeeze(-1), beta, updates, **kwargs)
    elif gate.size(-1) > 1:
        disable_recompute = output_gate is not None if kda_recompute is None else not kda_recompute
        y, _ = chunk_kda(q, k, v, gate, beta, chunk_size=kda_chunk_size,
                         disable_recompute=disable_recompute, **kwargs)
    else:
        y, _ = chunk_gated_delta_rule(q, k, v, gate.squeeze(-1), beta,
                                     disable_recompute=output_gate is not None, **kwargs)
    y = y.reshape(b, t, heads, dim)
    if output_gate is not None:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated
        return rms_norm_gated(y, output_gate.view_as(y), None, None, activation="swish", eps=1e-6)
    return y.float()
