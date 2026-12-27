"""CUDA graph gradient ownership for one backward or a full accumulation window."""
import pytest
import torch

from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.reasoning.instruction_sampling import GraphSample


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _Regression(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(-1, 1, 8, device="cuda"))
        self.bias = torch.nn.Parameter(torch.zeros(8, device="cuda"))
        self.unused = torch.nn.Parameter(torch.ones(8, device="cuda"))

    def forward(self, x, y, loss_reduction):
        assert loss_reduction == "sum"
        return (self.weight * x + self.bias - y).square().sum()


def _batch(i, rows=4):
    # Two overlapping, noncontiguous views, like next-token inputs and labels.
    data = torch.arange(rows * 9, device="cuda", dtype=torch.float32).view(rows, 9)
    data = ((data + 3 * i) % 17 - 8) / 8
    return data[:, :-1], data[:, 1:]


def _eager(model, x, y, divisor):
    total = model(x, y, loss_reduction="sum")
    (total / divisor).backward()
    return total.detach()


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_live_inference_sampler_preserves_training_graph_capture():
    transitions = torch.zeros(4, 8, device="cuda", dtype=torch.uint8)
    sampler = GraphSample(transitions)
    rng = torch.cuda.get_rng_state()
    with torch.inference_mode():
        logits = torch.arange(4, device="cuda", dtype=torch.float32)
        state = torch.tensor([0, 0, 1, 1, 8, 7], device="cuda")
        token, updated, status = sampler(logits, transitions, state)
        assert token.item() == 3 and status.item() == 7 and updated[1].item() == 1
    _exact(torch.cuda.get_rng_state(), rng)

    reference, model = _Regression(), _Regression()
    training = GraphedTrainStep(model, {}, single_backward=True)
    for i in range(4):
        reference.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        x, y = _batch(i)
        _exact(training(x, y, 32), _eager(reference, x, y, 32))
        _exact(model.weight.grad, reference.weight.grad)
    assert training.replays == 1

    with torch.inference_mode():
        token, _, _ = sampler(logits.flip(0), transitions, state)
        assert token.item() == 0
    _exact(torch.cuda.get_rng_state(), rng)


def test_single_backward_fresh_gradients_after_updates_and_fallbacks():
    reference, model = _Regression(), _Regression()
    graph = GraphedTrainStep(model, {}, single_backward=True)
    ref_opt, opt = (torch.optim.AdamW(m.parameters(), lr=.01, fused=True) for m in (reference, model))
    held = []
    for i in range(9):
        # Replay normally around both a different input shape and a new divisor.
        x, y = _batch(i, rows=3 if i == 5 else 4)
        divisor = 64 if i == 7 else 32
        ref_opt.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        expected = _eager(reference, x, y, divisor)
        actual = graph(x, y, divisor)
        _exact(actual, expected)
        if i >= 3 and i not in (5, 7):
            # Legacy graph accumulation exposes a zero gradient for an inactive
            # parameter. AdamW must still apply its ordinary state and decay step.
            reference.unused.grad = torch.zeros_like(reference.unused)
            _exact(graph.x, x)
            _exact(graph.y, y)
            held.append((actual, expected.clone()))
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            _exact(p.grad, q.grad)
        ref_opt.step()
        opt.step()
        _exact(model.state_dict(), reference.state_dict())
        _exact(opt.state_dict(), ref_opt.state_dict())
        # A replay must replace all old values, including the unused grad buffer.
        for p in model.parameters():
            if p.grad is not None:
                p.grad.fill_(123 + i)
    assert (graph.warmups, graph.replays, graph.fallbacks) == (3, 4, 2)
    for previous, expected in held:
        _exact(previous, expected)


def test_single_backward_rejects_existing_grads_before_any_work():
    model = _Regression()
    graph = GraphedTrainStep(model, {}, single_backward=True)
    for i in range(6):
        x, y = _batch(i, rows=3 if i == 5 else 4)
        model.zero_grad(set_to_none=True)
        # Reject even a zero buffer on a parameter excluded from the loss.
        p = model.unused if i % 2 else model.weight
        old = torch.full_like(p, float(i % 2 == 0))
        p.grad = old.clone()
        counters = graph.warmups, graph.replays, graph.fallbacks
        with pytest.raises(RuntimeError, match="set_to_none"):
            graph(x, y, 32)
        assert counters == (graph.warmups, graph.replays, graph.fallbacks)
        _exact(p.grad, old)
        model.zero_grad(set_to_none=True)
        graph(x, y, 32)
    assert (graph.warmups, graph.replays, graph.fallbacks) == (3, 2, 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_default_graph_accumulates_existing_and_replayed_gradients(dtype):
    reference, model = _Regression(), _Regression()
    reference.to(dtype=dtype)
    model.to(dtype=dtype)
    graph = GraphedTrainStep(model, {})
    held = []
    for window in range(4):
        reference.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        for micro in range(2):
            # Capture on the second microbatch, with gradients already present.
            x, y = _batch(2 * window + micro)
            x, y = x.to(dtype), y.to(dtype)
            expected = _eager(reference, x, y, 64)
            actual = graph(x, y, 64)
            _exact(actual, expected)
            held.append((actual, expected))
            _exact(model.weight.grad, reference.weight.grad)
            _exact(model.bias.grad, reference.bias.grad)
    assert (graph.warmups, graph.replays, graph.fallbacks) == (3, 5, 0)
    for actual, expected in held:
        _exact(actual, expected)


def test_single_backward_clears_newly_empty_experts_and_masked_batches():
    """Replays can switch every expert or remove all supervision."""
    pytest.importorskip("triton")
    if not torch.version.cuda or not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires CUDA BF16")
    from nanochat.gpt import GPTConfig, MLP
    from nanochat.training_routes.experts import SparseExperts, finish_routing

    class RoutedLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config = GPTConfig(n_embd=128, experts=4, expert_top_k=2, expert_hidden_dim=192,
                               ffn_activation="swiglu", router_bias_rate=.01)
            self.layer = SparseExperts(config, MLP)
            self.layer.grouped = self.layer.require_grouped = True
            self.layer.fused = False

        def forward(self, x, mask, loss_reduction):
            return (self.layer(x).float().square() * mask).sum()

    model = RoutedLoss().cuda()
    graph = GraphedTrainStep(model, {}, single_backward=True)
    for step in range(7):
        start = 2 * (step % 2)
        model.layer.route_bias.fill_(-2)
        model.layer.route_bias[start:start + 2] = 2
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        mask = torch.full((128, 1), float(step != 5), device="cuda")
        model.zero_grad(set_to_none=True)
        total = graph(x, mask, 128)
        counts = [0] * 4
        counts[start:start + 2] = [128, 128]
        assert model.layer.pending_counts.tolist() == counts
        finish_routing(model, discard=True)
        if step == 5:
            assert total.item() == 0
            assert all(p.grad.count_nonzero() == 0 for p in model.parameters())
        for i, expert in enumerate(model.layer.experts):
            if not counts[i]:
                assert all(p.grad.count_nonzero() == 0 for p in expert.parameters())
            elif step != 5:
                assert expert.c_proj.weight.grad.count_nonzero() > 0
    assert graph.replays == 4 and graph.fallbacks == 0


def test_packed_fa2_graph_covers_every_legal_offset():
    pytest.importorskip("flash_attn")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires CUDA BF16")
    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(149)
    cfg = GPTConfig(n_layer=2, n_embd=128, n_head=2, n_kv_head=2, sequence_len=128,
                    vocab_size=256, compute_dtype="bfloat16", window_pattern="L")
    model = GPT(cfg).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "fa2")
    eager = GPT(cfg).cuda()
    eager.init_weights()
    eager.load_state_dict(model.state_dict())
    eager.configure_attention_backend("cuda", "fa2")
    model.require_graph = True
    graph = GraphedTrainStep(model, {}, single_backward=True, preserve_none=True)
    x = torch.randint(256, (2, 128), device="cuda")
    y = torch.randint(256, x.shape, device="cuda")
    positions = torch.arange(128, device="cuda").expand_as(x)
    for span in (2, 16, 32, 32, 2, 1):
        docs = (positions // span).contiguous()
        eager.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = eager(x, y, loss_reduction="sum", document_ids=docs)
        (expected / x.numel()).backward()
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = graph(x, y, x.numel(), documents=docs)
        torch.testing.assert_close(actual, expected.detach())
        for (name, got), (_, want) in zip(model.named_parameters(), eager.named_parameters(), strict=True):
            assert (got.grad is None) == (want.grad is None), name
            if want.grad is not None:
                torch.testing.assert_close(got.grad, want.grad)
    assert graph.replays == 3 and graph.fallbacks == 0
    assert graph.offset_count == graph.offsets.numel() == x.numel() + 1
