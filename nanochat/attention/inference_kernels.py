"""Experimental inference kernels for explicit matched-checkpoint A/B runs.

Import directly for experiments. QSA can also opt into the common sparse_forward.
Keep optional dependencies lazy so standard inference works without FlashInfer.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .flashinfer_qsa import sparse_forward


SPARSE_KERNELS = ("sdpa", "flashinfer", "flashmla", "fa3", "triton-mqa")
QSA_KERNELS = ("default", "sdpa", "flashinfer", "flashinfer-qsa")
LINEAR_KERNELS = ("default", "torch", "fla", "flashkda")


@dataclass(frozen=True)
class InferenceKernels:
    sparse_prefill: str = "sdpa"
    sparse_decode: str = "sdpa"
    qsa: str = "default"
    qsa_append: str = "default"
    indexer: str = "torch"
    linear: str = "default"
    mla: str = "sdpa"

    def __post_init__(self):
        for name, allowed in (
            ("sparse_prefill", SPARSE_KERNELS), ("sparse_decode", SPARSE_KERNELS),
            ("qsa", QSA_KERNELS), ("qsa_append", QSA_KERNELS[:-1]),
            ("indexer", ("torch", "sgl-kernel")),
            ("linear", LINEAR_KERNELS),
            ("mla", ("sdpa", "flashinfer")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"Invalid inference kernel for {name}: {getattr(self, name)!r}")

    def sparse(self, pos, tokens):
        return self.sparse_decode if pos and tokens == 1 else self.sparse_prefill


def _packed_ids(ids, visible, stride):
    offsets = torch.arange(ids.size(0), device=ids.device)[:, None, None] * stride
    return (ids + offsets).masked_fill(~visible, -1).flatten(0, 1).to(torch.int32)


def _require_cuda(q, name, *, bf16=False):
    allowed = (torch.bfloat16,) if bf16 else (torch.bfloat16, torch.float16)
    if torch.is_grad_enabled() or not q.is_cuda or q.dtype not in allowed:
        precision = "BF16" if bf16 else "BF16/FP16"
        raise ValueError(f"{name} requires CUDA {precision} inference without gradients")


@torch.compiler.disable
def flashinfer_indexed_qsa(q, k, v, ids, bias):
    _require_cuda(q, "FlashInfer indexed QSA", bf16=True)
    if (torch.cuda.get_device_capability(q.device) not in ((10, 0), (10, 3))
            or q.shape[2:] != (12, 256) or k.shape[2:] != (1, 256)):
        raise ValueError("FlashInfer indexed QSA requires SM100/SM103 and 12 Q / 1 KV heads of width 256")
    if ids.size(-1) % 4 != 3 or ids.size(-1) >= 2052:
        raise ValueError("FlashInfer indexed QSA requires four-token groups and at most 2052 padded slots")
    if q.size(1) != k.size(1):
        raise ValueError("FlashInfer indexed QSA requires full initial prefill with matching Q/KV lengths")
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("FlashInfer indexed QSA does not provide deterministic execution")
    try:
        from flashinfer.qsa import qsa_indexed_forward
    except ImportError as error:
        raise RuntimeError("Install FlashInfer with the cuDNN indexed QSA API") from error
    # Preserve four-token alignment at each packed batch boundary.
    padding = -k.size(1) % 4
    b, t = q.shape[:2]
    packed_ids = _packed_ids(ids, bias.isfinite(), t + padding).reshape(b, t, -1)
    packed_ids = F.pad(packed_ids, (0, 1, 0, padding), value=-1).flatten(0, 1).contiguous()
    packed_q, packed_k, packed_v = (F.pad(x, (0, 0, 0, 0, 0, padding)).flatten(0, 1).contiguous()
                                    for x in (q, k, v))
    out, _, _ = qsa_indexed_forward(packed_q, packed_k, packed_v, packed_ids)
    return out.view(b, t + padding, *q.shape[2:])[:, :t]


@torch.compiler.disable
def sparse_attention(name, q, k, v, ids, bias, scale, *, latent=False):
    _require_cuda(q, name, bf16=name in ("flashmla", "triton-mqa"))
    if name == "flashinfer":
        width = v.size(-1)
        padded = F.pad(v, (0, q.size(-1) - width)) if width < q.size(-1) else v
        return sparse_forward(q, k, padded, ids, bias, scale=scale)[..., :width]
    if name == "triton-mqa":
        if q.size(3) != 64 or q.size(2) > 16 or k.shape[2:] != (1, 64) or v.shape != k.shape:
            raise ValueError("Triton Sparse MQA requires head width 64, at most 16 query heads and one KV head")
        if ids.size(-1) > 128 or scale != 64 ** -0.5:
            raise ValueError("Triton Sparse MQA requires at most 128 selected slots and the standard scale")
        from .sparse_cuda import IndexedMQA
        return IndexedMQA.apply(q.contiguous(), k.contiguous(), v.contiguous(),
                                ids.contiguous(), bias.to(q.dtype).contiguous())
    if name == "flashmla":
        heads, width = q.size(2), v.size(-1)
        if k.size(2) != 1 or heads > 128:
            raise ValueError("FlashMLA sparse requires one KV head and at most 128 query heads")
        if not latent:
            if k.size(-1) > 64 or width > 512:
                raise ValueError("FlashMLA expansion for independent K/V requires K<=64 and V<=512")
            # FlashMLA reads V from the prefix of K. Put independent V there
            # and zero the corresponding Q channels so scores still use K alone.
            q = F.pad(q, (512, 64 - q.size(-1)))
            k = torch.cat((F.pad(v, (0, 512 - width)), F.pad(k, (0, 64 - k.size(-1)))), -1)
        elif width != 512 or k.size(-1) not in (512, 576):
            raise ValueError("FlashMLA sparse latent attention requires V=512 and QK=512/576")
        if heads not in (64, 128):
            q = F.pad(q, (0, 0, 0, 64 - heads if heads < 64 else 128 - heads))
        try:
            from flash_mla import flash_mla_sparse_fwd
        except ImportError as error:
            raise RuntimeError("Install deepseek-ai/FlashMLA with flash_mla_sparse_fwd") from error
        indices = _packed_ids(ids, bias.isfinite(), k.size(1))
        indices = F.pad(indices, (0, -indices.size(-1) % 64), value=-1).unsqueeze(1)
        out, _, _ = flash_mla_sparse_fwd(q.flatten(0, 1).contiguous(), k.flatten(0, 1).contiguous(),
                                           indices, scale, d_v=512)
        return out.reshape(*q.shape[:-1], 512)[:, :, :heads, :width]
    if name == "fa3":
        return _fa3_selected(q, k, v, ids, bias.isfinite(), scale, latent)
    raise ValueError(f"Unsupported sparse attention kernel: {name}")


def _fa3_selected(q, k, v, ids, visible, scale, latent):
    from nanochat.flash_attention import resolve_attention_backend

    # For absorbed MLA use FA3's QV term for the latent part of QK.
    width = v.size(-1)
    if latent:
        qv, q = q.split((width, q.size(-1) - width), dim=-1)
        k = k[..., width:]
    else:
        qv = None
    backend = resolve_attention_backend(q.device, q.dtype, q.size(-1), "fa3")
    func = getattr(backend.implementation, "flash_attn_varlen_func", None)
    if func is None:
        raise RuntimeError("The selected FA3 implementation does not export flash_attn_varlen_func")
    slots = _packed_ids(ids, visible, k.size(1))
    slots = slots.masked_select(slots >= 0).long()
    counts = visible.flatten(0, 1).sum(-1, dtype=torch.int32)
    kv_ptr = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    q_ptr = torch.arange(counts.numel() + 1, device=q.device, dtype=torch.int32)
    params = {} if qv is None else {"qv": qv.flatten(0, 1).contiguous()}
    out = func(q.flatten(0, 1).contiguous(), k.flatten(0, 1).index_select(0, slots),
               v.flatten(0, 1).index_select(0, slots), q_ptr, kv_ptr, 1, ids.size(-1),
               softmax_scale=scale, causal=False, **params)
    if isinstance(out, tuple):
        out = out[0]
    return out.reshape(*q.shape[:-1], width)


@torch.compiler.disable
def flashinfer_mla(q, memory, rotary, scale):
    _require_cuda(q, "FlashInfer MLA")
    try:
        from flashinfer.mla import BatchMLAPagedAttentionWrapper
    except ImportError as error:
        raise RuntimeError("Install FlashInfer with BatchMLAPagedAttentionWrapper") from error
    b, t, heads, _ = q.shape
    length = memory.size(1)
    width, rope_width = memory.size(-1), rotary.size(-1)
    q_content, q_rope = q.split((width, rope_width), dim=-1)
    # A page is one token. All request page IDs belong to that request.
    qo_ptr = torch.arange(b + 1, device=q.device, dtype=torch.int32) * t
    kv_ptr = torch.arange(b + 1, device=q.device, dtype=torch.int32) * length
    pages = torch.arange(b * length, device=q.device, dtype=torch.int32)
    lengths = torch.full((b,), length, device=q.device, dtype=torch.int32)
    workspace = torch.empty(128 * 1024 * 1024, device=q.device, dtype=torch.uint8)
    wrapper = BatchMLAPagedAttentionWrapper(workspace, backend="auto")
    wrapper.plan(qo_ptr, kv_ptr, pages, lengths, heads, width, rope_width, 1,
                 t > 1, scale, q.dtype, memory.dtype)
    out = wrapper.run(q_content.flatten(0, 1).contiguous(), q_rope.flatten(0, 1).contiguous(),
                      memory.flatten(0, 1).contiguous(), rotary.flatten(0, 1).contiguous())
    return out.reshape(b, t, heads, width)
