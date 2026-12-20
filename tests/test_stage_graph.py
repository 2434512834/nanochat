from types import SimpleNamespace

import pytest
import torch

from nanochat.gpu_profiles.stage_graph import enable_training_graphs, graph_enabled
from scripts.training_cli import sft_parser


def test_stage_graph_defaults():
    args = sft_parser().parse_args([])
    assert args.cuda_graph == "on" and graph_enabled(args, "cuda:0")
    assert not graph_enabled(args, "cpu")
    assert not graph_enabled(args, "cuda", 2)
    assert not graph_enabled(SimpleNamespace(ffn_sharding=True), "cuda")
    assert not graph_enabled(SimpleNamespace(expert_parallel=True), "cuda")
    assert not graph_enabled(sft_parser().parse_args(["--cuda-graph=off"]), "cuda")


def test_training_only(monkeypatch):
    calls = []
    def compile_forward(fn, *, mode, dynamic):
        assert mode == "reduce-overhead" and dynamic is False
        def run(x):
            calls.append(x)
            return fn(x)
        return run
    monkeypatch.setattr(torch, "compile", compile_forward)
    model = torch.nn.Linear(2, 2)
    enable_training_graphs(model)
    x = torch.ones(2)
    model(x).sum().backward()
    with torch.no_grad():
        model(x)
    model.eval()(x)
    assert calls == [x]
    assert set(model.state_dict()) == {"weight", "bias"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pairwise_replay(monkeypatch):
    from copy import deepcopy
    replays = []
    replay = torch.cuda.CUDAGraph.replay
    def count(graph):
        replays.append(id(graph))
        return replay(graph)
    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", count)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(),
                                torch.nn.Linear(32, 1)).cuda()
    eager = deepcopy(model)
    enable_training_graphs(model)
    for n in [8] * 6 + [5, 8]:
        a, b = torch.randn(2, n, 16, device="cuda")
        for net in (model, eager):
            net.zero_grad()
            (net(a) - net(b)).square().mean().backward()
        for p, q in zip(model.parameters(), eager.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)
            with torch.no_grad():
                p.add_(p.grad, alpha=-0.01)
                q.add_(q.grad, alpha=-0.01)
    assert len(replays) > len(set(replays))
