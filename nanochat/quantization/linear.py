"""Native dense projection selection and inference-only packed execution."""

from dataclasses import replace
from fnmatch import fnmatchcase
import torch
from torch import nn
import torch.nn.functional as F
from nanochat.attention_common import Linear, CausalSelfAttention
from nanochat.mx_quant import _FakeMX
from .codec import activation, decode


def selection(model, c):
    from nanochat.gpt import MLP

    if not c.enabled:
        return {}
    if any(
        type(b.attn) is not CausalSelfAttention
        or type(b.mlp) is not MLP
        or hasattr(b.attn, "_qkv_sources")
        for b in model.transformer.h
    ):
        raise ValueError("Only native unpacked dense MHA/GQA and dense FFNs supported")
    if model.config.mx_qat and (
        c.weight_dtype != "mx_fp4" or c.activation_dtype != "mx_fp8"
    ):
        raise ValueError(
            "MX training requires matching MX activation and weight encoding"
        )
    result = {}
    for name, m in model.named_modules(remove_duplicate=False):
        if not any(fnmatchcase(name, p) for p in c.target_modules) or any(
            fnmatchcase(name, p) for p in c.excluded_modules
        ):
            continue
        if name not in ("lm_head", "transformer.wte") and not any(
            fnmatchcase(name, p)
            for p in ("transformer.h.*.attn.c_*", "transformer.h.*.mlp.c_*")
        ):
            raise ValueError(f"Unsupported target {name}")
        if name == "transformer.wte":
            if (
                c.qat_enabled
                or c.method != "rtn"
                or c.activation_dtype != "none"
                or c.backend not in ("auto", "reference")
            ):
                raise ValueError("Only reference embedding RTN supported")
        elif not isinstance(m, Linear) or m.bias is not None:
            raise ValueError(name)
        result[name] = replace(c, weight_dtype=c.overrides.get(name, c.weight_dtype))
    if model.config.mx_qat and any(
        name not in result
        for name, m in model.named_modules()
        if type(m).__name__ == "MXLinear"
    ):
        raise ValueError("Pack every MX projection")
    if not result or c.overrides.keys() - result.keys():
        raise ValueError("No targets or unmatched overrides")
    params = list(model.named_parameters(remove_duplicate=False))
    ptrs = [id(p) if p.is_meta else p.untyped_storage().data_ptr() for _, p in params]
    if any(
        ptrs.count(ptr) > 1 and n.removesuffix(".weight") in result
        for (n, _), ptr in zip(params, ptrs)
    ):
        raise ValueError("Cannot independently quantize tied weights")
    return result


class Packed(nn.Module):
    def __init__(self, c, width, tensors, divisor=None, embedding=False):
        super().__init__()
        self.c, self.in_features, self.embedding = c, width, embedding
        self.out_features = tensors[0].size(0)
        for name, t in zip(
            ("codes", "scales", "zeros", "divisor"), (*tensors, divisor)
        ):
            self.register_buffer(name, t)
        self.actual = "REFERENCE_DEQUANT"
        self.reason = None
        self.gemv = False

    def prepare_decode(self):
        """Opt-in runtime layout. Serialized weight shape and codes stay unchanged."""
        if self.training or not self.codes.is_cuda:
            raise ValueError("Decode preparation requires CUDA eval")
        if self.c.backend == "native" and self.c.weight_dtype == "int8":
            if self.in_features % 32 or self.out_features % 32:
                raise ValueError("INT8 decode layout requires aligned projections")
            self.codes = self.codes.T.contiguous().T
        elif self.c.backend == "fused" and self.c.weight_dtype == "int4":
            self.gemv = True
        else:
            raise ValueError("Expected native INT8 or fused INT4")

    @property
    def weight(self):
        # GPT device lookup for explicitly selected input embeddings.
        if self.embedding:
            return self.codes
        raise AttributeError("Packed module has no floating weight")

    def unpack(self, start=0, end=None, dtype=torch.float32):
        sl = slice(start, end)
        scales = slice(None) if self.c.granularity == "tensor" else sl
        return decode(
            self.codes[sl],
            self.scales[scales],
            None if self.zeros is None else self.zeros[scales],
            self.in_features,
            self.c,
            dtype,
        )

    def forward(self, x):
        if self.training:
            raise RuntimeError("Packed model is inference-only")
        if self.embedding:
            return F.embedding(x, self.unpack())
        if (
            x.ndim == 0
            or x.size(-1) != self.in_features
            or x.device != self.codes.device
        ):
            raise ValueError("Packed input width or device mismatch")
        c = self.c
        if self.divisor is not None:
            x = (x.float() / self.divisor).to(x.dtype)
        if c.activation_dtype == "mx_fp8":
            x = _FakeMX.apply(x, False)
        if c.activation_dtype == "int8":
            a, s = activation(x)
        if c.backend in ("native", "fused"):
            try:
                if c.backend == "fused":
                    if not (
                        x.is_cuda
                        and c.weight_dtype == "int4"
                        and c.symmetric
                        and c.granularity == "group"
                        and c.activation_dtype == "none"
                    ):
                        raise ValueError("Fused requires CUDA symmetric W4 grouped")
                    from .kernel import fused

                    y = fused(x, self.codes, self.scales, c.group_size, gemv=self.gemv)
                    self.actual = "FUSED_DEQUANT_GEMM"
                    return y
                if not (
                    c.weight_dtype == "int8"
                    and c.activation_dtype == "int8"
                    and c.granularity == "channel"
                    and c.symmetric
                    and self.in_features <= 131071
                ):
                    raise ValueError(
                        "Native requires per-channel symmetric W8A8 within INT32 range"
                    )
                m = a.numel() // self.in_features
                k, n = self.in_features, self.out_features
                block = F.pad(a.reshape(m, k), (0, -k % 32, 0, -m % 32))
                # Even all-zero F.pad clones the weight. Prepared transposes require no copy.
                w = (
                    self.codes
                    if not (k % 32 or n % 32)
                    else F.pad(self.codes, (0, -k % 32, 0, -n % 32))
                )
                y = torch._int_mm(block.contiguous(), w.T.contiguous())[:m, :n]
                self.actual = "NATIVE_LOW_PRECISION"
                return (
                    (y.float() * s.reshape(-1, 1) * self.scales.reshape(1, n))
                    .reshape(*x.shape[:-1], n)
                    .to(x.dtype)
                )
            except (ValueError, RuntimeError, ImportError, AttributeError) as exc:
                if not c.allow_fallback or isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                if isinstance(exc, RuntimeError) and not any(
                    word in str(exc).lower()
                    for word in (
                        "not implemented",
                        "not supported",
                        "unsupported",
                        "no kernel image",
                    )
                ):
                    raise
                self.reason = str(exc).splitlines()[0]
        if c.activation_dtype == "int8":
            x = (a.float() * s).to(x.dtype)
        self.actual = "REFERENCE_DEQUANT"
        if c.backend == "tiled":
            return torch.cat(
                [
                    F.linear(x, self.unpack(i, i + 128, x.dtype))
                    for i in range(0, self.out_features, 128)
                ],
                -1,
            )
        return F.linear(x, self.unpack(dtype=x.dtype))


@torch.no_grad()
def convert(model, c, inputs=None, frozen=None):
    from .ptq import transform

    if model.training or c.qat_enabled:
        raise ValueError("Use a private eval model and PTQ config")
    chosen = selection(model, c)
    report = {}
    for name, cfg in chosen.items():
        layer = model.get_submodule(name)
        w = layer.weight.detach().float()
        x = inputs(name) if inputs and name != "transformer.wte" else None
        data, divisor, stats = transform(w, cfg, x, (frozen or {}).get(name))
        packed = Packed(cfg, w.size(1), data, divisor, name == "transformer.wte").eval()
        approx = packed.unpack()
        if divisor is not None:
            approx = approx / divisor
        delta = approx.double() - w
        nbytes = sum(t.nbytes for t in packed.buffers())
        stats.update(
            shape=list(w.shape),
            count=w.numel(),
            before=layer.weight.nbytes,
            after=nbytes,
            mae=delta.abs().mean().item(),
            mse=delta.square().mean().item(),
            maximum=delta.abs().max().item(),
            relative_l2=(delta.norm() / w.double().norm().clamp_min(1e-30)).item(),
            cosine=F.cosine_similarity(approx.flatten(), w.flatten(), dim=0).item(),
        )
        if x is not None:
            stats["activation_mse"] = (
                (packed(x.to(model.compute_dtype)).float() - F.linear(x, w))
                .square()
                .mean()
                .item()
            )
        report[name] = stats
        model.set_submodule(name, packed)
        del layer, w, approx, delta, x
    return report
