"""Decode/prefill W4 grouped CUDA kernel. No dense weight allocation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _w4(X, Q, S, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr):
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.zeros((16, 32), tl.float32)
    for t in range(0, tl.cdiv(K, 32)):
        k = t * 32 + tl.arange(0, 32)
        x = tl.load(
            X + i[:, None] * K + k[None, :], (i[:, None] < M) & (k[None, :] < K), 0
        )
        b = tl.load(
            Q + j[:, None] * ((K + 1) // 2) + k[None, :] // 2,
            (j[:, None] < N) & (k[None, :] < K),
            0,
        )
        v = (b.to(tl.int32) >> ((k[None, :] % 2) * 4)) & 15
        s = tl.load(S + j * tl.cdiv(K, G) + t * 32 // G, j < N, 0)
        w = ((tl.where(v > 7, v - 16, v)) * s[:, None]).to(x.dtype)
        acc += tl.dot(x, tl.trans(w), input_precision="ieee")
    tl.store(Y + i[:, None] * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))


@triton.jit
def _decode(X, Q, S, Y, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr):
    # Load each packed byte once. One program reduces four output rows.
    j = tl.program_id(0) * 4 + tl.arange(0, 4)
    acc = tl.zeros((4, 256), tl.float32)
    for t in range(tl.cdiv(K, 512)):
        p = t * 256 + tl.arange(0, 256)
        k = p * 2
        mask = (j[:, None] < N) & (k[None, :] < K)
        b = tl.load(Q + j[:, None] * tl.cdiv(K, 2) + p[None, :], mask, 0).to(tl.int32)
        s = tl.load(S + j[:, None] * tl.cdiv(K, G) + k[None, :] // G, mask, 0)
        x0 = tl.load(X + k, k < K, 0)
        x1 = tl.load(X + k + 1, k + 1 < K, 0)
        w0 = ((((b & 15) ^ 8) - 8) * s).to(x0.dtype)
        w1 = ((((b >> 4) ^ 8) - 8) * s).to(x1.dtype)
        acc += w0.to(tl.float32) * x0[None, :] + w1.to(tl.float32) * x1[None, :]
    tl.store(Y + j, tl.sum(acc, axis=1), j < N)


def fused(x, q, s, group, *, gemv=False):
    k = x.size(-1)
    n = q.size(0)
    m = x.numel() // k
    if max(m * k, n * k, m * n) >= 2**31:
        raise ValueError("W4 kernel index overflow")
    y = x.new_empty((*x.shape[:-1], n))
    with torch.cuda.device(x.device):
        if gemv and m == 1:
            _decode[(triton.cdiv(n, 4),)](
                x.contiguous(), q.contiguous(), s.contiguous(), y, n, k, group
            )
            return y
        _w4[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
            x.contiguous(), q.contiguous(), s.contiguous(), y, m, n, k, group
        )
    return y
