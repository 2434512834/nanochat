"""The exact QSA selector must agree on IDs, including ties and invalid slots."""

import pytest
import torch

from nanochat.attention.qsa import QwenSparseAttention
from nanochat.attention.qsa_index import select_groups
from nanochat.model_config import GPTConfig


@pytest.fixture
def strict_matmul():
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def _layer(**options):
    cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=2, n_embd=64,
                    qsa_budget=options.pop("qsa_budget", 12), **options)
    return QwenSparseAttention(cfg, 3)


def _inputs(device, dtype, groups):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rng = torch.Generator(device=device).manual_seed(7821)
    query = torch.randn(2, 34, 4, 16, device=device, generator=rng)[:, ::2]
    keys = torch.randn(2, groups, 32, device=device, generator=rng)[..., ::2]
    # Exact ties span tiles and a one-column last tile. Changing GEMM shape
    # across tiles can turn these identical keys into unequal scores.
    keys[0, 1:] = keys[0, :1].clone()
    first = torch.arange(4 * groups, device=device)[::4][None]
    starts = torch.zeros(2, 17, device=device, dtype=torch.long)
    starts[1, 8:] = 17
    tail = starts + torch.arange(17, device=device) * 4
    tail[:, -1] = groups * 4
    return query.to(dtype).requires_grad_(), keys.to(dtype).requires_grad_(), first, starts, tail


@pytest.mark.parametrize("backend,stream,selected", [
    ("tiled", False, False), ("legacy", True, False), ("legacy", False, True),
    ("tiled", True, True), ("triton", False, False), ("triton", True, True),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_index_matches_reference_and_gradient(backend, stream, selected, dtype, strict_matmul):
    device = "cuda" if backend == "triton" else "cpu"
    args = _inputs(device, dtype, 33)
    layer = _layer(qsa_index_backend=backend, qsa_streaming_topk=stream, qsa_selected_backward=selected,
                   qsa_index_tile=8 if stream or backend == "tiled" else 512, qsa_index_reuse=True)
    scores, expected_ids = layer._rank(*args)
    expected = scores.gather(-1, expected_ids)
    values, ids = select_groups(layer, *args)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(values, expected)
    assert ids[0, -1].tolist() == [0, 1, 2]
    grad = torch.linspace(-1., 1., values.numel(), device=device).reshape_as(values)
    reference = torch.autograd.grad(expected, args[:2], grad)
    actual = torch.autograd.grad(values, args[:2], grad)
    for a, r in zip(actual, reference):
        assert torch.isfinite(a).all() and torch.count_nonzero(a)
        if dtype == torch.bfloat16:
            torch.testing.assert_close(a, r, rtol=8e-3, atol=1e-3)
        else:
            torch.testing.assert_close(a, r, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("backend", ["tiled", "triton"])
@pytest.mark.parametrize("packed", [True, False])
def test_compact_tokens_include_only_visible_groups_and_tail(backend, packed):
    device = "cuda" if backend == "triton" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    layer = _layer(qsa_index_backend=backend, qsa_streaming_topk=True, qsa_index_tile=5,
                   qsa_compact_indices=True, qsa_index_reuse=True)
    pos = torch.arange(41, device=device)
    starts = torch.tensor([5, 10], device=device)[:, None]
    docs = (None, (pos >= starts).long()) if packed else None
    q = torch.zeros(2, 41, 4, 16, device=device)
    k = torch.ones(2, 41, 16, device=device)
    cos = torch.ones(2, 41, 1, 8, device=device)
    with torch.inference_mode():
        parts = layer._mask(q, k, cos, cos * 0, docs, compact=True, chunk_size=8)
        ids, bias = (torch.cat(piece, 1) for piece in zip(*parts))
    assert ids.dtype == torch.int32
    for b, cut in enumerate((5, 10)):
        for i in range(41):
            start = cut if packed and i >= cut else 0
            tail = start + (i + 1 - start) // 4 * 4
            expected = list(range(start, min(tail, start + 12))) + list(range(tail, i + 1))
            assert ids[b, i, bias[b, i].isfinite()].tolist() == expected


def test_reference_graph_has_no_index_proxy():
    layer = _layer(qsa_streaming_topk=True, qsa_index_tile=1, qsa_selected_backward=True,
                   text_profile="qwen4", attention_layout="grouped-qsa", qsa_reference_graph=True, qsa_index_dim=16)
    args = _inputs("cpu", torch.float32, 3)
    values, ids = select_groups(layer, *args)
    assert not values.requires_grad
    assert torch.equal(ids, layer._rank(*args)[1])


def test_selected_backward_ignores_padded_nan_key():
    layer = _layer(qsa_selected_backward=True)
    q, keys, first, starts, tail = _inputs("cpu", torch.float32, 3)
    with torch.no_grad():
        keys[:, 1] = torch.nan
        starts.zero_()
        tail.fill_(4)
    values, _ = select_groups(layer, q, keys, first, starts, tail)
    assert values[..., 0].isfinite().all() and values[..., 1:].isneginf().all()
    dq, dk = torch.autograd.grad(values[..., 0].sum(), (q, keys))
    assert dq.isfinite().all() and dk.isfinite().all() and not dk[:, 1:].count_nonzero()


def test_triton_index_never_falls_back_to_cpu():
    layer = _layer(qsa_index_backend="triton")
    with pytest.raises(ValueError, match="CUDA"):
        select_groups(layer, *_inputs("cpu", torch.float32, 5))


def test_triton_index_uint_order_is_not_bf16_rounded():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from nanochat.attention.qsa_index_triton import score_topk

    dots = torch.tensor([1., 1.00001, 1.00002, 1.00001, 0., 0.], device="cuda").view(1, 1, 1, 6)
    first = torch.arange(6, device="cuda")[None]
    values, ids = score_topk(dots, first, first[:, :1], first[:, -1:], 1., 5)
    assert ids.tolist() == [[[2, 1, 3, 0, 4]]]
    assert torch.equal(values, dots.squeeze(2).gather(-1, ids))


@pytest.mark.parametrize("groups", [1, 8705])
@pytest.mark.parametrize("selected", [True, False])
def test_fused_top1_and_single_column_tail_match_full_ranking(groups, selected, strict_matmul):
    # 8705 crosses stable_indices' long-row threshold, the fused kernel's
    # per-tile limit, and has a one-column remainder. Row zero ties throughout.
    args = _inputs("cuda", torch.float32, groups)
    layer = _layer(qsa_index_backend="triton", qsa_budget=4, qsa_index_tile=512,
                   qsa_streaming_topk=True, qsa_selected_backward=selected)
    scores, ref_ids = layer._rank(*args)
    expected = scores.gather(-1, ref_ids)
    values, ids = select_groups(layer, *args)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(values, expected)
    assert values.requires_grad
    grads = torch.autograd.grad(values, args[:2], torch.ones_like(values))
    ref = torch.autograd.grad(expected, args[:2], torch.ones_like(expected))
    assert all(g.isfinite().all() for g in grads)
    torch.testing.assert_close(grads, ref, atol=2e-6, rtol=2e-5)


def test_reused_workspace_is_private_to_each_cuda_forward(strict_matmul):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    layer = _layer(qsa_index_backend="tiled", qsa_streaming_topk=True, qsa_index_tile=8,
                   qsa_selected_backward=True, qsa_index_reuse=True)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    pending = []
    for i, stream in enumerate(streams):
        with torch.cuda.stream(stream):
            args = _inputs("cuda", torch.float32, 33)
            if i:
                args[0].detach().neg_()
            values, ids = select_groups(layer, *args)
            pending.append((args, values, ids))
    # The first backward must consume the decisions from the first forward.
    for stream, (args, values, ids) in zip(streams, pending):
        with torch.cuda.stream(stream):
            ref, expected_ids = layer._rank(*args)
            expected = ref.gather(-1, expected_ids)
            assert torch.equal(ids, expected_ids)
            assert torch.equal(values, expected)
            actual = torch.autograd.grad(values, args[:2], torch.ones_like(values))
            reference = torch.autograd.grad(expected, args[:2], torch.ones_like(expected))
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)


def test_visible_and_masked_nonfinite_scores_are_not_turned_into_valid_groups():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from nanochat.attention.qsa_index_triton import score_topk

    dots = torch.tensor([-0., 0., torch.nan, torch.inf, -torch.inf, -torch.nan], device="cuda")
    dots = dots.repeat(1, 2, 1, 1)
    first = torch.arange(6, device="cuda")[None]
    starts = torch.zeros(1, 2, device="cuda", dtype=torch.long)
    tail = torch.tensor([[6, 2]], device="cuda")
    scores = dots.relu().sum(2).masked_fill(first[:, None] >= tail[..., None], -torch.inf)
    expected_ids = scores.argsort(dim=-1, descending=True, stable=True)
    values, ids = score_topk(dots, first, starts, tail, 1., 6)
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(values, scores.gather(-1, expected_ids), equal_nan=True)
