"""Optional FlashInfer sparse inference for QSA."""
import torch
import torch.nn.functional as F


def validate_flashinfer_execution(device, dtype, *, training=False, forward=False):
    """Check the same execution contract at inference load and at kernel dispatch."""
    if (training or (forward and torch.is_grad_enabled())
            or torch.device(device).type != "cuda" or dtype != torch.bfloat16):
        raise ValueError("FlashInfer QSA requires CUDA BF16 evaluation with gradients disabled")
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("FlashInfer QSA does not support deterministic execution")


def require_flashinfer():
    try:
        from flashinfer.sparse import BlockSparseAttentionWrapper
    except (ImportError, OSError) as error:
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


