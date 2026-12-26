"""Candidate kernels must not affect normal evaluation, deterministic or cached runs."""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available() or
                          torch.cuda.get_device_capability() not in ((8, 0), (8, 9)), reason="SM80/89")


def model(device, dtype="bfloat16"):
    cfg = GPTConfig(n_layer=1, sequence_len=512, vocab_size=512, n_embd=256,
                    n_head=4, n_kv_head=4, dsa_top_k=32, dsa_score_gap=4.,
                    window_pattern="L", compute_dtype=dtype)
    net = GPT(cfg).to(device)
    net.init_weights()
    net.configure_attention_backend(device, "sdpa")
    layer = net.transformer.h[0].attn
    layer.full_sequence_backend = "torch"
    torch.nn.init.normal_(layer.c_proj.weight, std=.01)
    return net, layer


def test_training_hook_is_not_an_inference_or_state_dict_option():
    net, layer = model("cpu", "float32")
    tokens = torch.arange(64)[None]
    keys = tuple(net.state_dict())
    net.eval()
    ref = net(tokens)
    layer.indexed_training = lambda *args: pytest.fail("training hook called in eval")
    assert torch.equal(ref, net(tokens))
    assert tuple(net.state_dict()) == keys
    net.train()
    layer.dense_warmup = True
    with pytest.raises(ValueError, match="active selector"):
        net(tokens)


def test_visible_and_legacy_selection_policy():
    _, layer = model("cpu", "float32")
    for policy in ("legacy", "visible"):
        layer.dsa_backward = policy
        scores = torch.tensor([[[0., -5., -torch.inf], [1., 2., 3.]]], requires_grad=True)
        counts = torch.tensor([[[1], [8]]])
        selected = layer._selection_scores(scores, count=counts)
        assert torch.equal(selected.isfinite(), torch.tensor([[[True, False, False], [True]*3]]))
        grad, = torch.autograd.grad(selected.sum(), scores)
        assert grad.tolist() == [[[float(policy == "legacy"), 0., 0.], [1.]*3]]


@cuda
@pytest.mark.parametrize("h,d,n", [(4, 64, 32), (8, 64, 64), (16, 128, 128), (32, 128, 256)])
def test_indexed_matches_fp32_repeated_slots_and_empty_rows(h, d, n):
    from nanochat.attention.indexed_train import _IndexedAttention
    torch.manual_seed(901)
    b, t = 2, 11
    q, k, v = [torch.randn(b, t, h, d, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    ids = torch.randint(t, (b, t, n), device="cuda")
    ids[:, :, 1] = ids[:, :, 0]
    bias = torch.zeros_like(ids, dtype=q.dtype)
    bias[:, 0] = -torch.inf
    bias[:, 1:, -3:] = -torch.inf
    bias.requires_grad_()
    y = _IndexedAttention.apply(q, k, v, ids, bias, 4, 2)
    dy = torch.randn_like(y)
    actual = torch.autograd.grad(y, (q, k, v, bias), dy)
    batch = torch.arange(b, device="cuda")[:, None, None]
    qr, kr, vr, br = [x.detach().float().requires_grad_() for x in (q, k, v, bias)]
    scores = (qr[:, :, None] * kr[batch, ids]).sum(-1) * d ** -.5 + br[..., None]
    probs = scores.masked_fill(~br.isfinite().any(-1)[..., None, None], 0).softmax(2)
    ref = (probs.masked_fill(~br.isfinite()[..., None], 0)[..., None] * vr[batch, ids]).sum(2)
    expected = torch.autograd.grad(ref, (qr, kr, vr, br), dy.float())
    for a, r in zip((y, *actual), (ref, *expected), strict=True):
        assert a.isfinite().all() and a.count_nonzero()
        assert (a.float() - r).norm() / r.norm() < .005
    assert not y[:, 0].count_nonzero() and not actual[-1][:, 0].count_nonzero()


@cuda
@pytest.mark.parametrize("block", [16, 32, 64, 128, 256])
def test_selector_tiles_exact_ids_masks_and_gradients(block):
    from nanochat.attention.indexed_train import TiledSelect
    torch.manual_seed(753)
    _, layer = model("cuda")
    t = 271
    iq, ik, w = [torch.randn(2, t, *shape, device="cuda", dtype=torch.bfloat16,
                              requires_grad=True) for shape in [(4, 32), (32,), (4,)]]
    with torch.no_grad():
        w[:, 67:92].zero_()
    pos = torch.arange(t, device="cuda")
    segments = torch.stack((pos // 97, pos // 137))
    visible = ((pos <= pos[:, None]) & (pos >= pos[:, None] - 61)
               & (segments[:, :, None] == segments[:, None]))
    ref_ids, ref = layer._select(iq, ik, w, visible)
    ids, selected, counts = TiledSelect.apply(iq, ik, w, (pos, segments, 61), 61, 32, block)
    got = layer._selection_scores(selected, count=counts)
    assert torch.equal(ids, ref_ids) and torch.equal(got, ref)
    assert torch.equal(counts, visible.sum(-1, keepdim=True))
    assert all(v.numel() <= 2*t*4*32 for v in selected.grad_fn.saved_tensors)
    seed = torch.randn_like(got).masked_fill(~got.isfinite(), 0)
    for a, r in zip(*(torch.autograd.grad(y, (iq, ik, w), seed) for y in (got, ref)), strict=True):
        assert a.isfinite().all() and a.count_nonzero()
        assert (a-r).float().norm() / r.float().norm() < .012


@cuda
def test_indexed_full_gpt_isolated_gradients_and_reject_deterministic():
    from nanochat.attention.indexed_train import indexed_training
    torch.manual_seed(902)
    net, layer = model("cuda")
    x = torch.randint(512, (2, 258), device="cuda")
    tokens = x[:, :-1]
    docs = torch.arange(257, device="cuda").expand(2, -1) // 91 % 2
    layer.indexed_training = indexed_training(128)
    before = net(tokens, document_ids=docs)
    altered = tokens.clone()
    altered[:, :91] = 0
    with torch.no_grad():
        assert torch.equal(before[:, 91:], net(altered, document_ids=docs)[:, 91:])
    loss = net(tokens, x[:, 1:], document_ids=docs)
    loss.backward()
    for proj in (layer.index_q, layer.index_k, layer.index_weight, layer.c_q, layer.c_k, layer.c_v):
        assert proj.weight.grad.isfinite().all() and proj.weight.grad.count_nonzero()
    with pytest.raises(ValueError, match="launch"):
        indexed_training(65)
    with pytest.raises(ValueError, match="Unsupported"):
        net(tokens[:, :1])
    old, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(ValueError, match="atomic"):
            # The guard must fire before projections require a deterministic cuBLAS workspace.
            layer.indexed_training(layer, None, None, None, None, None, None, -1, None)
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)


@cuda
def test_compact_selector_keeps_only_selected_dots_and_preserves_gradients():
    from nanochat.attention.indexed_train import enable_experiment
    torch.manual_seed(1)
    net, layer = model("cuda")
    q, k, w = (torch.randn(2, 257, *s, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for s in ((4, 32), (32,), (4,)))
    mask = torch.ones((257, 257), device="cuda", dtype=torch.bool).tril()
    indices, full = layer._candidates(q, k, w, mask)
    with pytest.raises(ValueError, match="full Triton"):
        enable_experiment(net, "experimental-compact", 2, 4096)
    enable_experiment(net, "experimental-compact", 2, 257)
    ids, compact = layer._candidates(q, k, w, mask)
    assert torch.equal(indices, ids) and torch.equal(full, compact)
    assert compact.grad_fn.saved_tensors[3].shape == (2, 257, 4, 32)
    seed = torch.randn_like(full).masked_fill(~full.isfinite(), 0)
    for a, r in zip(*(torch.autograd.grad(y, (q, k, w), seed) for y in (compact, full)), strict=True):
        assert r.count_nonzero() and (a-r).float().norm() / r.float().norm() < .012


@cuda
def test_masked_kv_not_loaded_and_zero_visible_rows_are_finite():
    from nanochat.attention.indexed_train import _IndexedAttention
    q = torch.ones(1, 32, 4, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    k, v = (torch.ones_like(q, requires_grad=True) for _ in range(2))
    ids = torch.arange(32, device=q.device).expand(1, 32, 32).contiguous()
    bias = q.new_full(ids.shape, -torch.inf)
    bias[:, 1:, 0] = 0
    with torch.no_grad():
        k[:, 1:] = torch.nan
        v[:, 1:] = torch.inf
    out = _IndexedAttention.apply(q, k, v, ids, bias.requires_grad_(), 4, 2)
    assert not out[:, 0].count_nonzero() and (out[:, 1:] == 1).all()
    out.sum().backward()
    assert all(x.grad.isfinite().all() for x in (q, k, v, bias))
    assert not v.grad[:, 1:].count_nonzero() and (v.grad[:, 0] == 31).all()


@cuda
def test_long_selector_matches_reference_across_both_sort_boundaries():
    from nanochat.attention.indexed_train import TiledSelect
    torch.manual_seed(101)
    _, layer = model("cuda")
    t = 8211
    pos = torch.arange(t, device="cuda")
    # Check the last Triton tile, both stable selection algorithms and a partial tile.
    rows = pos[[0, 31, 4095, 4096, 4097, 8191, 8192, 8209, 8210]]
    segments = (pos // 4097)[None]
    q, k, w = (torch.randn(1, t, *s, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for s in ((4, 32), (32,), (4,)))
    with torch.no_grad():
        w[:, 8192].zero_()
    ids, scores, counts = TiledSelect.apply(q, k, w, (pos, segments, -1), -1, 32, 256)
    visible = (pos <= rows[:, None]) & (segments[:, rows, None] == segments[:, None, :])
    dense = layer._scores(q[:, rows], k, w[:, rows], visible)
    expected = dense.argsort(dim=-1, descending=True, stable=True)[..., :32]
    ref = dense.gather(-1, expected)
    actual = scores[:, rows]
    assert torch.equal(counts[:, rows], visible.sum(-1, keepdim=True))
    assert torch.equal(ids[:, rows], expected) and torch.equal(actual, ref)
    seed = torch.randn_like(ref).masked_fill(~ref.isfinite(), 0.)
    for a, r in zip(*(torch.autograd.grad(y, (q, k, w), seed) for y in (actual, ref)), strict=True):
        assert r.count_nonzero() and (a-r).float().norm() / r.float().norm() < .012
