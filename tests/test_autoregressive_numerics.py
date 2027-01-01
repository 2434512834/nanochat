"""Regression cases for the plain 13K decoder, without a dataset or a checkpoint."""

import pytest
import torch
from torch.nn import functional as F


VOCAB = 13_000
GRADIENT_LIMIT = 1e-3


@pytest.fixture
def bf16_device(request):
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
            or not torch.cuda.is_bf16_supported()):
        pytest.skip("requires native CUDA BF16")
    # The model initializer uses the global generator. Do not perturb other tests.
    with torch.random.fork_rng():
        torch.manual_seed(getattr(request, "param", 127))
        yield torch.device("cuda")


@pytest.fixture
def decoder(bf16_device):
    from nanochat.gpt import GPT, GPTConfig

    config = GPTConfig(
        sequence_len=512, vocab_size=VOCAB, n_layer=4, n_head=4, n_kv_head=2,
        n_embd=256, text_profile="plain", ffn_hidden_dim=768,
        ffn_activation="swiglu", embedding_precision="C", compute_dtype="bfloat16",
    )
    model = GPT(config).to(bf16_device)
    model.init_weights()
    assert model.configure_attention_backend("cuda", "sdpa") == "sdpa"
    return model.train()


def _backward(model, loss):
    assert torch.isfinite(loss)
    model.zero_grad(set_to_none=True)
    loss.backward()
    return torch.cat([p.grad.detach().float().flatten() for p in model.parameters()])


def _check_gradient(actual, reference):
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    assert reference.norm() > 0
    error = float((actual - reference).norm() / reference.norm())
    assert error < GRADIENT_LIMIT, f"gradient relative L2 {error:.8g} >= {GRADIENT_LIMIT}"


def _response_batch(bf16_device):
    # D03 has 5,760 positions but only 1,113 supervised rows. Tiny examples
    # can use the same GEMM algorithm in both branches and miss this regression.
    stream = torch.randint(256, (16, 361), device=bf16_device)
    x = stream[:, :-1].contiguous()
    labels = stream[:, 1:].clone()
    lengths = torch.tensor(
        [54, 69, 57, 88, 78, 52, 61, 64, 58, 90, 82, 48, 88, 59, 79, 86],
        device=bf16_device,
    )
    active = torch.arange(360, device=bf16_device) >= (360 - lengths[:, None])
    labels.masked_fill_(~active, -1)
    assert int(active.sum()) == 1113
    return x, labels, active


@pytest.mark.parametrize("mode", ["before", "after"])
def test_variable_response_projection_preserves_dense_gradient(decoder, bf16_device, mode):
    x, labels, active = _response_batch(bf16_device)
    dense = decoder(x, labels)
    reference = _backward(decoder, dense)
    if mode == "before":
        loss = decoder(x, labels, sparse_lm_head_capacity=1113)
    else:
        loss = F.cross_entropy(decoder(x)[active], labels[active])
    torch.testing.assert_close(loss.detach(), dense.detach(), rtol=1e-5, atol=1e-6)
    _check_gradient(_backward(decoder, loss), reference)


def test_sparse_head_preserves_three_adamw_updates(decoder, bf16_device):
    import copy

    x, labels, _ = _response_batch(bf16_device)
    with torch.no_grad():
        states = decoder(x, logits_mode="hidden")
    # Hold the backbone fixed so a different head update cannot change its input.
    sparse = copy.deepcopy(decoder)
    heads = [net.lm_head.weight for net in (decoder, sparse)]
    optimizers = [torch.optim.AdamW([weight], lr=4e-5) for weight in heads]
    for _ in range(3):
        losses = (decoder._training_loss(states, labels, "mean"),
                  sparse._sparse_supervised_loss(states, labels, "mean", 1113))
        torch.testing.assert_close(*losses, rtol=1e-5, atol=1e-6)
        deltas, moments = [], []
        for loss, weight, opt in zip(losses, heads, optimizers, strict=True):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            before = weight.detach().clone()
            opt.step()
            deltas.append(weight.detach() - before)
            moments.append(opt.state[weight])
        _check_gradient(heads[1].grad, heads[0].grad)
        for key in ("exp_avg", "exp_avg_sq"):
            _check_gradient(moments[1][key], moments[0][key])
        assert deltas[0].norm() > 0
        assert (deltas[1] - deltas[0]).norm() < 0.01 * deltas[0].norm()


def test_compiled_verified_sparse_rows_match_dense_backward(bf16_device):
    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(128)
    config = GPTConfig(sequence_len=32, n_layer=1, n_head=4, n_kv_head=2, n_embd=128,
                       vocab_size=512, compute_dtype="bfloat16", embedding_precision="C",
                       text_profile="plain", ffn_activation="swiglu", ffn_hidden_dim=384)
    model = GPT(config).to(bf16_device)
    model.init_weights()
    for block in model.transformer.h:
        for layer in (block.attn, block.mlp):
            torch.nn.init.normal_(layer.c_proj.weight, std=0.02)
    assert model.configure_attention_backend("cuda", "sdpa") == "sdpa"
    x = torch.randint(512, (2, 23), device=bf16_device)
    y = x.roll(1, 1)
    y[:, :14] = -1
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    dense = compiled(x, y)
    reference = _backward(model, dense)
    options = dict(sparse_lm_head_capacity=20, sparse_lm_head_targets_verified=True)
    loss = compiled(x, y, **options)
    torch.testing.assert_close(loss, dense, rtol=1e-5, atol=1e-6)
    _check_gradient(_backward(model, loss), reference)
    ignored = compiled(x, torch.full_like(y, -1), **options)
    assert ignored == 0 and _backward(model, ignored).count_nonzero() == 0


def test_compiled_sft_response_sum_preserves_dense_gradient(decoder, bf16_device):
    # Real SFT compiles the verified-capacity path and normalizes a summed
    # loss outside the graph. The small mean-loss example misses this GEMM.
    x, labels, active = _response_batch(bf16_device)
    decoder.fused_softcap_ce = False
    compiled = torch.compile(decoder, fullgraph=True, dynamic=False)
    count = int(active.sum())
    dense = compiled(x, labels, loss_reduction="sum")
    expected = _backward(decoder, dense / count)
    sparse = compiled(x, labels, loss_reduction="sum", sparse_lm_head_capacity=count,
                      sparse_lm_head_targets_verified=True)
    torch.testing.assert_close(sparse, dense, rtol=1e-5, atol=1e-6)
    _check_gradient(_backward(decoder, sparse / count), expected)


def test_compiled_head_backward_does_not_duplicate_logits_gradient(decoder, bf16_device):
    # Isolate the head. Adding dX to dW used to allocate a second [B*T, V]
    # BF16 gradient, hundreds of times larger than a single row of dX.
    _, labels, _ = _response_batch(bf16_device)
    decoder.fused_softcap_ce = False
    score = torch.compile(decoder._training_loss, fullgraph=True, dynamic=False)
    weight = decoder.lm_head.weight
    states = torch.randn(*labels.shape, weight.size(1), device=bf16_device, dtype=torch.bfloat16)

    def measure(need_input):
        x = states.detach().requires_grad_(need_input)

        def backward():
            x.grad = weight.grad = None
            loss = score(x, labels, "sum")
            (loss / 1113).backward()

        backward()  # Compile and initialize the GEMMs before measuring.
        x.grad = weight.grad = None
        torch.cuda.synchronize(bf16_device)
        torch.cuda.reset_peak_memory_stats(bf16_device)
        start = torch.cuda.memory_allocated(bf16_device)
        backward()
        torch.cuda.synchronize(bf16_device)
        peak = torch.cuda.max_memory_allocated(bf16_device) - start
        assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.count_nonzero()
        assert (x.grad is not None) == need_input
        if need_input:
            assert x.grad.isfinite().all() and x.grad.count_nonzero()
        return peak

    weight_only = measure(False)
    both = measure(True)
    logits_bytes = labels.numel() * weight.size(0) * states.element_size()
    # Allow dX, its FP32 accumulator and allocator rounding, but no full dy copy.
    assert both - weight_only < logits_bytes // 2, (both, weight_only, logits_bytes)


@pytest.mark.parametrize("compiled", [False, True])
def test_frozen_head_still_propagates_to_hidden_states(bf16_device, compiled):
    from nanochat.attention.dense import Linear

    head = Linear(64, 512, bias=False, device=bf16_device)
    head.fp32_backward = True
    head.requires_grad_(False)
    forward = torch.compile(head, fullgraph=True) if compiled else head
    x = torch.randn(3, 13, 64, device=bf16_device, dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn(3, 13, 512, device=bf16_device, dtype=torch.bfloat16)
    forward(x).backward(upstream)
    dx = torch.mm(upstream.flatten(0, 1), head.weight.bfloat16(), out_dtype=torch.float32)
    torch.testing.assert_close(x.grad, dx.bfloat16().view_as(x), rtol=0, atol=0)
    assert head.weight.grad is None


def test_compiled_bf16_head_updates_match_fp32_accumulation(bf16_device):
    from nanochat.attention.dense import Linear

    head = Linear(64, 512, bias=False, device=bf16_device)
    head.fp32_backward = True
    reference = torch.nn.Parameter(head.weight.detach().clone())
    compiled = torch.compile(head, fullgraph=True)
    actual_opt = torch.optim.AdamW(head.parameters())
    expected_opt = torch.optim.AdamW([reference])
    for _ in range(3):
        inputs = torch.randn(4, 64, 2, device=bf16_device, dtype=torch.bfloat16)[:, :, 0]
        inputs.requires_grad_()
        upstream = torch.randn(4, 512, device=bf16_device, dtype=torch.bfloat16)
        actual_opt.zero_grad(set_to_none=True)
        out = compiled(inputs)
        out.backward(upstream)
        expected = F.linear(inputs.detach(), reference.detach().bfloat16())
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        dx = torch.mm(upstream, reference.detach().bfloat16(), out_dtype=torch.float32)
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            reference.grad = upstream.float().T @ inputs.detach().float()
        finally:
            torch.set_float32_matmul_precision(previous)
        torch.testing.assert_close(inputs.grad, dx.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(head.weight.grad, reference.grad, rtol=0, atol=0)
        actual_opt.step()
        expected_opt.step()
        torch.testing.assert_close(head.weight, reference, rtol=0, atol=0)
        for key, value in expected_opt.state[reference].items():
            torch.testing.assert_close(actual_opt.state[head.weight][key], value, rtol=0, atol=0)


def test_head_weight_gradient_tiles_match_same_input_fp32(monkeypatch):
    from nanochat.attention import dense

    # Small integer products sum exactly in FP32 across both GEMM shapes.
    x = torch.arange(7 * 12).reshape(7, 12).remainder(9).bfloat16()[:, ::2]
    dy = torch.arange(7 * 9).reshape(7, 9).remainder(5).bfloat16()
    w = torch.empty(dy.size(1), x.size(1), dtype=torch.bfloat16)
    expected = dy.float().T @ x.float()
    for budget in (14, 128):
        monkeypatch.setattr(dense, "_HEAD_WEIGHT_FP32_TILE_ELEMENTS", budget)
        dx, dw = dense._bf16_head_backward(dy, x, w, False, True)
        assert dx.shape == (0,) and dx.dtype == x.dtype
        assert dw.dtype == torch.float32
        torch.testing.assert_close(dw, expected, rtol=0, atol=0)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_saturated_softcap_keeps_positive_loss(bf16_device, reduction):
    pytest.importorskip("triton")
    from nanochat.training_routes.softcap_ce import softcap_ce

    logits = torch.full((3, 13056), -30.0, dtype=torch.bfloat16, device=bf16_device)
    logits[:, VOCAB:] = float("nan")
    logits[0, 7] = 17.375
    logits[2, VOCAB - 1] = 17.5
    logits.requires_grad_()
    labels = torch.tensor([7, -1, VOCAB - 1], device=bf16_device)
    capped = 15 * torch.tanh(logits[:, :VOCAB].double() / 15)
    ref = F.cross_entropy(capped, labels, ignore_index=-1, reduction=reduction)
    loss = softcap_ce(logits, labels, reduction, vocab_size=VOCAB)
    grad, = torch.autograd.grad(loss.sum(), logits)
    assert torch.isfinite(loss).all() and torch.isfinite(grad).all()
    assert grad[1].count_nonzero() == 0 and grad[:, VOCAB:].count_nonzero() == 0
    ref_grad, = torch.autograd.grad(ref.sum(), logits)
    torch.testing.assert_close(loss.double(), ref, rtol=1e-4, atol=0)
    valid = labels != -1
    torch.testing.assert_close(grad[valid, labels[valid]], ref_grad[valid, labels[valid]], rtol=0.01, atol=0)
    if reduction == "none":
        assert loss[1] == 0
        ref, loss = ref[labels != -1], loss[labels != -1]
    assert (ref > 0).all()
    assert (loss > 0).all(), f"finite nontrivial softmax produced CE {loss.detach().tolist()}"


def test_softcap_saves_fp32_gradient_for_bf16_rows(bf16_device):
    pytest.importorskip("triton")
    from nanochat.training_routes.softcap_ce import softcap_ce

    vocab, padded = 96, 104
    logits = torch.randn(3, padded, dtype=torch.bfloat16, device=bf16_device)
    logits[:, vocab:] = torch.nan
    logits.requires_grad_()
    targets = torch.tensor([vocab - 1, -1, 0], device=bf16_device)
    upstream = torch.tensor([.25, 0., -.5, 0., 2.], device=bf16_device)[::2]
    saved = []

    def record(tensor):
        saved.append((tensor.shape, tensor.dtype))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        losses = softcap_ce(logits, targets, "none", vocab_size=vocab)

    reference = F.cross_entropy(
        15 * torch.tanh(logits[:, :vocab].double() / 15), targets, reduction="none", ignore_index=-1,
    )
    actual_grad, = torch.autograd.grad(losses, logits, upstream)
    expected_grad, = torch.autograd.grad(reference, logits, upstream.to(reference.dtype))
    torch.testing.assert_close(losses.double(), reference, rtol=1e-6, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=.01, atol=0)
    assert actual_grad[1].count_nonzero() == 0
    assert actual_grad[:, vocab:].count_nonzero() == 0
    assert saved == [(torch.Size((3, vocab)), torch.float32)]


def _gqa_batch(model, device, length):
    # Zero output projections would hide attention errors on a fresh model.
    for block in model.transformer.h:
        for layer in (block.attn, block.mlp):
            torch.nn.init.normal_(layer.c_proj.weight, std=0.02)
    x = torch.randint(VOCAB, (3, 2 * length), device=device)[:, ::2]
    assert not x.is_contiguous()
    return x, torch.randint_like(x, high=VOCAB)


@pytest.mark.parametrize("route", ["sparse", "fa2"])
def test_decoder_first_update_and_adam_moments_match(decoder, bf16_device, route):
    import copy

    if route == "fa2":
        pytest.importorskip("flash_attn")
        x, labels = _gqa_batch(decoder, bf16_device, 65)
    else:
        x, labels, _ = _response_batch(bf16_device)
    other = copy.deepcopy(decoder)
    options = {}
    if route == "fa2":
        # Generic sdpa deliberately selects Math for BF16 training.
        assert decoder.configure_attention_backend("cuda", "sdpa-fa2") == "sdpa-fa2"
        assert other.configure_attention_backend("cuda", "fa2") == "fa2"
    else:
        options = dict(sparse_lm_head_capacity=1113, sparse_lm_head_targets_verified=True)

    def step(model, **kwargs):
        optimizer = model.setup_optimizer()
        before = [p.detach().float().clone() for p in model.parameters()]
        loss = model(x, labels, **kwargs)
        grad = _backward(model, loss)
        optimizer.step()
        delta = torch.cat([(p.detach().float() - old).flatten()
                           for p, old in zip(model.parameters(), before, strict=True)])
        adam = [optimizer.state[p] for p in model.parameters() if "exp_avg_sq" in optimizer.state.get(p, {})]
        assert adam
        moments = [torch.cat([slot[key].float().flatten() for slot in adam])
                   for key in ("exp_avg", "exp_avg_sq")]
        return loss.detach(), grad, delta, moments

    loss, grad, update, moments = step(decoder)
    actual, other_grad, other_update, other_moments = step(other, **options)
    torch.testing.assert_close(actual, loss, rtol=1e-5, atol=1e-6)
    _check_gradient(other_grad, grad)
    for reference, value in zip(moments, other_moments, strict=True):
        _check_gradient(value, reference)
    # Before the fix the first update differed by 8.63% (sparse) or 5.92% (FA2).
    assert update.norm() > 0
    assert (other_update - update).norm() < 0.01 * update.norm()


@pytest.mark.parametrize("bf16_device,length", [
    pytest.param(seed, length, id=str(length) if seed == 127 else f"{seed}-{length}")
    for seed in (127, 42, 12) for length in (17, 65, 127, 128, 129, 257)
], indirect=["bf16_device"])
def test_bf16_fa2_gqa_gradient_against_sdpa(decoder, bf16_device, length):
    pytest.importorskip("flash_attn")
    model = decoder
    x, labels = _gqa_batch(model, bf16_device, length)
    # Pin PyTorch FlashAttention. The Math oracle is in test_cuda_sdpa_reference.
    assert model.configure_attention_backend("cuda", "sdpa-fa2") == "sdpa-fa2"
    expected = _backward(model, model(x, labels))
    assert model.configure_attention_backend("cuda", "fa2") == "fa2"
    _check_gradient(_backward(model, model(x, labels)), expected)
