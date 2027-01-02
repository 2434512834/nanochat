"""Optional full-sequence training operators from fla-core 0.6.2."""
from importlib.metadata import version

import torch

from .fa2_train import packed_offsets


def add_posttrain_backend_argument(parser):
    parser.add_argument("--full-sequence-backend", choices=("standard", "fla"),
                        help="Use experimental FLA for eligible uncached CUDA BF16 GDN/KDA. "
                             "Resume inherits the stage checkpoint's setting.")


def configure_posttrain_backend(model, requested, *, saved=None):
    """Install the recurrent kernel choice before the first post-training forward."""
    if saved is not None:
        previous = saved.get("full_sequence_backend") or "standard"
        if requested is not None and requested != previous:
            raise ValueError("--full-sequence-backend conflicts with the checkpoint training policy")
        requested = previous
    if requested in (None, "standard"):
        return None  # Preserve the existing resume contract for standard execution.
    if requested != "fla":
        raise ValueError(f"Unsupported post-training full-sequence backend {requested!r}")

    from .gdn import GatedDeltaNet

    layers = [block.attn for block in model.transformer.h if isinstance(block.attn, GatedDeltaNet)]
    if not layers or any(layer.updates != 1 or layer.grouped_values or layer.dim > 256 for layer in layers):
        raise ValueError("Post-training FLA requires GDN/KDA with one update, ungrouped values and head width <= 256")
    device = model.get_device()
    if (device.type != "cuda" or model.compute_dtype != torch.bfloat16
            or torch.cuda.get_device_capability(device) < (8, 0)):
        raise ValueError("Post-training FLA requires CUDA with native BF16")
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("Post-training FLA is unavailable with strict deterministic algorithms")
    try:
        from fla.modules.causal_conv1d import causal_conv1d
        from fla.modules.norm.fused_norm_gate import rms_norm_gated
        from fla.ops.gated_delta_product import chunk_gated_delta_product
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.kda import chunk_kda

        if version("fla-core") != "0.6.2" or not all(map(callable, (
            causal_conv1d, rms_norm_gated, chunk_gated_delta_product, chunk_gated_delta_rule, chunk_kda,
        ))):
            raise ImportError("expected the operators from fla-core 0.6.2")
    except ImportError as error:
        raise ValueError(f"Install fla-core==0.6.2 for post-training FLA ({error})") from error
    for layer in layers:
        layer.full_sequence_backend = "fla"
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(f"Post-training FLA configured for {len(layers)} GDN/KDA layers. "
              "Sequences shorter than 8 tokens and KV-cache calls use the standard recurrence.", flush=True)
    return "fla"


def fla_delta(raw, log_decay, beta, taps, keep=None, *, offsets=None, output_gate=None, save_product=False,
              kda_chunk_size=64, kda_pack_qkv=False):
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
        y, _ = chunk_kda(q, k, v, gate, beta, chunk_size=kda_chunk_size,
                         disable_recompute=True, **kwargs)
    else:
        y, _ = chunk_gated_delta_rule(q, k, v, gate.squeeze(-1), beta,
                                     disable_recompute=True, **kwargs)
    y = y.reshape(b, t, heads, dim)
    if output_gate is not None:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated
        return rms_norm_gated(y, output_gate.view_as(y), None, None, activation="swish", eps=1e-6)
    return y.float()
