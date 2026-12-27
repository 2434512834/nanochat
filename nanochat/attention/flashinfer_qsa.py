"""Optional FlashInfer sparse inference. QSA dispatch uses sparse_forward only.

The selected-token replay supplies gradients for external experiments.
"""
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def attend_selected(q, k, v, ids, bias):
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    return F.scaled_dot_product_attention(
        q.unsqueeze(-2), k[batch, ids].transpose(2, 3), v[batch, ids].transpose(2, 3),
        enable_gqa=q.size(2) != k.size(2), attn_mask=bias[:, :, None, None].to(q.dtype),
    ).squeeze(-2)


def require_flashinfer():
    try:
        from flashinfer.sparse import BlockSparseAttentionWrapper
    except ImportError as error:
        raise RuntimeError(
            "FlashInfer QSA requires flashinfer.sparse.BlockSparseAttentionWrapper. "
            "Install a compatible build or select --qsa-attention-backend compact."
        ) from error
    return BlockSparseAttentionWrapper


def sparse_forward(q, k, v, ids, bias, *, scale=None):
    wrapper_type = require_flashinfer()
    batch, queries, q_heads, dim = q.shape
    keys, kv_heads = k.shape[1:3]
    # Flatten the batches into one block-diagonal BSR problem. Token-sized
    # blocks express partial causal tails and documents starting mid-block.
    visible = bias.isfinite()
    offsets = torch.arange(batch, device=ids.device)[:, None, None] * keys
    indices = (ids + offsets).masked_select(visible).int()
    counts = visible.flatten(0, 1).sum(-1, dtype=torch.int32)
    indptr = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    # Each invocation owns its plan and scratch space on the caller's stream.
    workspace = torch.empty(128 * 1024 * 1024, device=q.device, dtype=torch.uint8)
    wrapper = wrapper_type(workspace)
    wrapper.plan(
        indptr, indices, batch * queries, batch * keys, 1, 1, q_heads, kv_heads, dim,
        q_data_type=q.dtype, kv_data_type=k.dtype, o_data_type=q.dtype, sm_scale=scale, non_blocking=False,
    )
    output = wrapper.run(q.flatten(0, 1).contiguous(), k.flatten(0, 1).contiguous(),
                         v.flatten(0, 1).contiguous())
    return output.reshape_as(q)


class FlashInferQSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, bias, chunk):
        ctx.save_for_backward(q, k, v, ids, bias)
        ctx.chunk = chunk
        return sparse_forward(q, k, v, ids, bias)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        q, k, v, ids, bias = ctx.saved_tensors
        need_q, need_k, need_v, _, need_bias, _ = ctx.needs_input_grad
        grad_q = torch.empty_like(q) if need_q else None
        grad_k = torch.zeros_like(k, dtype=torch.float32) if need_k else None
        grad_v = torch.zeros_like(v, dtype=torch.float32) if need_v else None
        grad_bias = torch.empty_like(bias) if need_bias else None
        # The indexer proxy is zero in the forward pass. Replay its full
        # differentiable bias here, along with the selected Q/K/V computation.
        with torch.enable_grad():
            key = k.detach().requires_grad_(need_k)
            value = v.detach().requires_grad_(need_v)
            for start in range(0, q.size(1), ctx.chunk):
                sl = slice(start, start + ctx.chunk)
                query = q[:, sl].detach().requires_grad_(need_q)
                bias_chunk = bias[:, sl].detach().requires_grad_(need_bias)
                inputs = (query, key, value, bias_chunk)
                output = attend_selected(query, key, value, ids[:, sl], bias_chunk)
                grads = iter(torch.autograd.grad(
                    output, [x for x in inputs if x.requires_grad], grad_output[:, sl],
                ))
                if need_q:
                    grad_q[:, sl] = next(grads)
                if need_k:
                    grad_k.add_(next(grads))
                if need_v:
                    grad_v.add_(next(grads))
                if need_bias:
                    grad_bias[:, sl] = next(grads)
        return (grad_q, grad_k.to(k.dtype) if need_k else None,
                grad_v.to(v.dtype) if need_v else None, None, grad_bias, None)


@torch.compiler.disable
def flashinfer_attention(q, k, v, ids, bias, chunk):
    if torch.is_grad_enabled():
        return FlashInferQSA.apply(q, k, v, ids, bias, chunk)
    return sparse_forward(q, k, v, ids, bias)
