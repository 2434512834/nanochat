"""Opt-in API adaptations for the PyTorch 2.4 single-device acceptance runtime."""

import os


def _pre_hook(module, hook):
    return module._register_load_state_dict_pre_hook(hook, with_module=True)


def _fp32_mm(original, a, b, out_dtype=None, **kwargs):
    if out_dtype is None:
        return original(a, b, **kwargs)
    import torch

    if (out_dtype != torch.float32 or a.dtype not in (torch.float16, torch.bfloat16)
            or b.dtype != a.dtype or a.device.type != "cuda" or b.device != a.device
            or kwargs.get("out") is not None):
        raise TypeError("Torch 2.4 compatibility supports CUDA FP16/BF16 mm with FP32 output")
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("Torch 2.4 FP32-output mm requires TF32 disabled")
    # Use the exact quantized inputs and accumulate in FP32.
    return original(a.float(), b.float(), **kwargs)


def _gqa(original, q, k, v, *args, enable_gqa=False, **kwargs):
    if type(enable_gqa) is not bool:
        raise TypeError("enable_gqa must be a boolean")
    if enable_gqa:
        heads, groups = q.shape[-3], k.shape[-3]
        if not groups or groups != v.shape[-3] or heads % groups:
            raise ValueError("Invalid GQA head ratio")
        if heads != groups:
            # Autograd sums the repeated K/V gradient contributions per group.
            ratio = heads // groups
            k = k.repeat_interleave(ratio, dim=-3)
            v = v.repeat_interleave(ratio, dim=-3)
    return original(q, k, v, *args, **kwargs)


class _ForceEagerStance:
    """Match the immediate and context-scoped use of the newer eager stance."""

    def __init__(self, config, stance):
        if stance != "force_eager":
            raise ValueError("Torch 2.4 compatibility supports only the force_eager stance")
        self.config = config
        self.previous = config.disable
        config.disable = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.config.disable = self.previous


PATCHES = {}
if __name__ == "sitecustomize" and os.environ.get("NANOCHAT_TORCH24_COMPAT") == "1":
    # This adapter certifies eager workloads. Disable Dynamo at interpreter
    # startup before project modules can create compiled wrappers.
    if os.environ.setdefault("TORCHDYNAMO_DISABLE", "1") != "1":
        raise RuntimeError("Torch 2.4 acceptance requires TORCHDYNAMO_DISABLE=1")
    import torch
    from functools import wraps

    if not torch.__version__.startswith("2.4."):
        raise RuntimeError("Requested Torch 2.4 compatibility on a different PyTorch version")

    if not hasattr(torch.nn.Module, "register_load_state_dict_pre_hook"):
        torch.nn.Module.register_load_state_dict_pre_hook = _pre_hook
        PATCHES["register_load_state_dict_pre_hook"] = _pre_hook

    original_mm = torch.mm

    @wraps(original_mm)
    def mm(a, b, *, out_dtype=None, **kwargs):
        return _fp32_mm(original_mm, a, b, out_dtype, **kwargs)

    torch.mm = PATCHES["mm_out_dtype"] = mm

    if not hasattr(torch.compiler, "set_stance"):
        from torch._dynamo import config

        def set_stance(stance):
            return _ForceEagerStance(config, stance)

        torch.compiler.set_stance = PATCHES["force_eager"] = set_stance

    original_sdpa = torch.nn.functional.scaled_dot_product_attention

    @wraps(original_sdpa)
    def scaled_dot_product_attention(q, k, v, *args, enable_gqa=False, **kwargs):
        return _gqa(original_sdpa, q, k, v, *args, enable_gqa=enable_gqa, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = PATCHES["sdpa_enable_gqa"] = scaled_dot_product_attention
