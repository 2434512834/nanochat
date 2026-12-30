import pytest
import torch

from nanochat.gpt import GPTConfig, MLP
from nanochat.training_routes.experts import SparseExperts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backend,aux,isolated", [
    ("fa2", False, False), ("sdpa", False, False), ("fa2", True, False),
    ("sdpa", False, True), ("sdpa", True, True),
])
def test_default_graph_accumulation(backend, aux, isolated):
    if backend == "fa2":
        pytest.importorskip("flash_attn")
    from nanochat.attention.fa2_train import GraphedTrainStep, graph_blocker
    from nanochat.gpt import GPT
    from nanochat.training_routes.experts import finish_routing
    from scripts.training_cli import base_parser

    cfg = GPTConfig(sequence_len=128, vocab_size=512, n_layer=1, n_embd=128, n_head=2,
                    n_kv_head=2, compute_dtype="bfloat16", experts=4, expert_top_k=2,
                    expert_hidden_dim=128, router_bias_rate=.01, mtp_attention=aux)
    torch.manual_seed(913)
    m = GPT(cfg).cuda()
    m.init_weights()
    m.configure_attention_backend("cuda", backend)
    layer = m.transformer.h[0].mlp
    for expert in layer.experts:
        torch.nn.init.normal_(expert.c_proj.weight, std=.02)
    assert m.fused_softcap_ce and layer.grouped and layer.fused
    assert graph_blocker(m, base_parser().parse_args([]), torch.device("cuda"), False) is None
    options = {}
    if aux:
        options.update(mtp_depth=1, mtp_bos=1, router_z_loss=.001, return_loss_components=True)
    graph = GraphedTrainStep(m, options, isolated_warmup=isolated)
    for window in range(5):
        batches = [(torch.randint(512, (2, 128), device="cuda"),
                    torch.arange(128, device="cuda").repeat(2, 1) // (17 + window + i))
                   for i in range(2)]
        if window == 3:
            # Use the maximum legal packed FA2 density after sparse warmup.
            batches[0] = (batches[0][0], torch.arange(128, device="cuda").repeat(2, 1))
        # A CUDA backward uses the streams established by its forward.
        # Keep this eager reference on the stream used to capture the same model.
        current = torch.cuda.current_stream()
        graph.stream.wait_stream(current)
        with torch.cuda.stream(graph.stream):
            m.zero_grad(set_to_none=True)
            for x, ids in batches:
                value = m(x, x, document_ids=ids, loss_reduction="sum", **options)
                ref, ref_components = value if aux else (value, None)
                (ref / 512).backward()
                ref = ref.detach()
            expected = [p.grad.clone() for p in m.parameters() if p.grad is not None]
            counts = layer.pending_counts.clone()
            finish_routing(m, discard=True)
        current.wait_stream(graph.stream)
        m.zero_grad(set_to_none=True)
        for i, (x, ids) in enumerate(batches):
            actual = graph(x, x, 512, ids)
            if backend == "fa2" and window == 3 and i == 0:
                assert graph.offset_count == graph.offsets.numel() == ids.numel() + 1
        if aux:
            actual, graph_components = actual
            torch.testing.assert_close(graph_components, ref_components)
        torch.testing.assert_close(ref.detach(), actual)
        torch.testing.assert_close(layer.pending_counts, counts)
        for a, b in zip(expected, (p.grad for p in m.parameters() if p.grad is not None), strict=True):
            torch.testing.assert_close(a, b, rtol=.02, atol=.0002)
        finish_routing(m)
    assert graph.fallbacks == 0
    assert graph.replays == (10 if isolated else 7)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="requires CUDA BF16")
@pytest.mark.parametrize("k,activation,shared", [(1, "relu2", False), (2, "relu2", False),
                                               (2, "swiglu", False), (2, "swiglu", True)])
def test_grouped_training(k, activation, shared, monkeypatch):
    pytest.importorskip("triton")
    torch.manual_seed(123)
    cfg = GPTConfig(n_embd=128, experts=4, expert_top_k=k, expert_hidden_dim=192,
                    ffn_activation=activation, router_bias_rate=.01, shared_expert=shared)
    layer = SparseExperts(cfg, MLP).cuda()
    layer.route_bias[1] = -2  # empty expert in the middle
    x = torch.randn(3, 83, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)

    def run(grouped):
        layer.grouped = grouped
        layer.pending_counts = None
        y, balance, z = layer(x, report=True)
        grads = torch.autograd.grad(y, (x, *layer.parameters()), grad)
        return y, layer.pending_counts, balance, z, *grads

    expected = run(False)
    monkeypatch.setattr("nanochat.training_routes.experts.local_dispatch", None)
    actual = run(True)
    assert actual[1][1] == 0
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=.02, rtol=.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_softcap_ce(reduction):
    pytest.importorskip("triton")
    from nanochat.gpt import _supervised_cross_entropy
    from nanochat.training_routes.softcap_ce import softcap_ce

    for v in (320, 8192, 32768, 65536, 128003, 131072):
        x = (torch.randn(8, v, device="cuda") * 10).requires_grad_()
        for y in (torch.linspace(-1, v - 1, 8, device="cuda").long(),
                  torch.full((8,), -1, device="cuda")):
            ref = _supervised_cross_entropy(15 * torch.tanh(x / 15), y, reduction)
            actual = softcap_ce(x, y, reduction)
            torch.testing.assert_close(actual, ref)
            grad = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0],
                                       torch.autograd.grad(ref, x, grad)[0])


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="requires CUDA BF16")
def test_graph_replay_training(monkeypatch):
    pytest.importorskip("triton")
    from nanochat.gpt import GPT
    monkeypatch.setenv("NANOCHAT_FUSED_CE", "1")
    monkeypatch.setenv("NANOCHAT_MOE_GROUPED", "1")
    monkeypatch.setenv("NANOCHAT_MOE_FUSED", "1")
    cfg = GPTConfig(sequence_len=64, vocab_size=512, n_layer=1, n_embd=128, n_head=2,
                    n_kv_head=2, compute_dtype="bfloat16", experts=4,
                    expert_top_k=2, expert_hidden_dim=128)
    with torch.cuda.stream(torch.cuda.Stream()), torch.device("cuda"):
        torch.manual_seed(234)
        model = GPT(cfg)
        model.init_weights()
        model.configure_attention_backend("cuda", "sdpa")
        for expert in model.transformer.h[0].mlp.experts:
            torch.nn.init.normal_(expert.c_proj.weight, std=.02)
        x = torch.randint(512, (2, 65))

        def forward_backward():
            model.zero_grad(set_to_none=True)
            loss = model(x[:, :-1], targets=x[:, 1:])
            loss.backward()
            return loss.detach()

        for _ in range(3):
            forward_backward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward_backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        for _ in range(2):
            x.random_(512)
            graph.replay()
            expected = forward_backward()
            torch.testing.assert_close(captured, expected)
            for a, b in zip(grads, (p.grad for p in model.parameters() if p.grad is not None), strict=True):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=.02)
