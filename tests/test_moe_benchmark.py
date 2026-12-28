"""Paired benchmark control flow on CPU, plus real CUDA replay when available."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from nanochat.gpu_profiles import loss
from nanochat.gpt import GPT, GPTConfig
from scripts import bench_moe_speed as bench


def test_each_mode_rewinds_model_adam_rng_and_batches(monkeypatch):
    # Replace only CUDA plumbing with CPU tensors. Run the public benchmark,
    # including autograd and an actual AdamW update on every batch.
    seen = {False: [], True: []}
    current = {}
    data = torch.arange(32 * 1025).reshape(32, 1, 1025) % 8192

    class Tiny(torch.nn.Module):

        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.weight = torch.nn.Parameter(torch.tensor(1.))

        def init_weights(self):
            pass

        def configure_attention_backend(self, device, backend):
            assert backend == "sdpa"

        def forward(self, x, targets):
            state = current["optimizer"].state.get(self.weight, {})
            assert torch.equal(x[:, 1:], targets[:, :-1])
            seen[self.fused_softcap_ce].append((
                x[0, 0].item(), self.weight.item(), torch.rand(()).item(),
                tuple(float(state.get(k, 0)) for k in ("step", "exp_avg", "exp_avg_sq")),
            ))
            # Make backend-specific warmup updates observable after an incorrect rewind.
            return self.weight.square() * (2 if self.fused_softcap_ce else 1)

    original_optimizer = bench.mixed_optimizer

    def observe_optimizer(model, **kwargs):
        opt = original_optimizer(model, **kwargs)
        current["optimizer"] = opt
        return opt

    def configure(model, args, device):
        model.fused_softcap_ce = args.fused_ce == "on"
        return model.fused_softcap_ce

    cuda = SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                           max_memory_allocated=lambda: 1, get_rng_state=torch.get_rng_state,
                           set_rng_state=torch.set_rng_state)
    cpu = SimpleNamespace(cuda=cuda, device=lambda _: torch.device("cpu"),
                          manual_seed=torch.manual_seed, get_rng_state=torch.get_rng_state,
                          set_rng_state=torch.set_rng_state, randint=lambda *_a, **_k: data,
                          isfinite=torch.isfinite)
    monkeypatch.setattr(bench, "mixed_optimizer", observe_optimizer)
    monkeypatch.setattr(bench, "GPT", Tiny)
    monkeypatch.setattr(bench, "torch", cpu)
    monkeypatch.setattr(loss, "configure", configure)
    monkeypatch.setenv("MOE_BATCH", "1")
    monkeypatch.setenv("DENSE_MODES", "dense ce")
    monkeypatch.setenv("MOE_STEPS", "3")
    monkeypatch.setenv("MOE_ROUNDS", "3")
    bench.benchmark(0, 1, None)
    plain, fused = seen.values()
    assert plain[0] == fused[0]
    assert len(plain) == len(fused)
    assert [row[0] for row in plain] == [row[0] for row in fused]
    # Both timed rounds rewind weights, moments, RNG and the first input batch.
    assert plain[-6] == fused[-6]
    for trace in seen.values():
        assert trace[-6][1:] == trace[0][1:]
        assert trace[-6:-3] == trace[-3:]
        assert [row[3][0] for row in trace[-6:]] == [0, 1, 2] * 2
        assert [row[0] for row in trace[-6:]] == data[:3, 0, 0].tolist() * 2


@pytest.mark.parametrize("mode,experts,error", [("grouped", 4, "grouped-gemm"), ("fused", 4, "grouped-gemm"),
                                                ("ce", 0, "fused-ce"), ("graph", 0, "fused-ce")])
def test_required_cuda_backends_reject_cpu(mode, experts, error):
    model = GPT(GPTConfig(sequence_len=8, vocab_size=128, n_layer=1, n_embd=64, n_head=1,
                          n_kv_head=1, compute_dtype="float32", experts=experts))
    with pytest.raises(ValueError, match=error):
        bench._configure_mode(model, mode, 1, torch.device("cpu"))


def test_replay_refreshes_static_input_before_every_launch(monkeypatch):
    # This covers the Python copy/replay order, not CUDA graph correctness.
    observed = []
    output = torch.tensor(0)

    def capture(batch):
        def replay():
            observed.append(batch.clone())
            output.copy_(batch.sum())
        graph.replay = replay
        return output

    graph = SimpleNamespace()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "graph", lambda _: nullcontext())
    data = torch.arange(12).reshape(4, 3)
    original = data.clone()
    run = bench._capture_step(capture, data[0])
    for batch in data:
        assert run(batch).item() == batch.sum().item()
    torch.testing.assert_close(torch.stack(observed), original)
    torch.testing.assert_close(data, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_cuda_graph_replay_matches_eager_adamw_with_changing_batches():
    with torch.cuda.stream(torch.cuda.Stream()):
        data = torch.arange(24, device="cuda", dtype=torch.float32).reshape(6, 4)
        p = torch.nn.Parameter(torch.ones(4, device="cuda"))
        ref = torch.nn.Parameter(p.detach().clone())
        opt = torch.optim.AdamW([p], fused=True, capturable=True)
        oracle = torch.optim.AdamW([ref], fused=True, capturable=True)

        def step(batch, weight=p, optimizer=opt):
            optimizer.zero_grad(set_to_none=True)
            value = (weight - batch).square().sum()
            value.backward()
            optimizer.step()
            return value.detach()

        for batch in data[:3]:
            step(batch)
            step(batch, ref, oracle)
        replay = bench._capture_step(step, data[0])
        for batch in data[3:]:
            torch.testing.assert_close(replay(batch), step(batch, ref, oracle))
            torch.testing.assert_close(p, ref)
            torch.testing.assert_close(opt.state[p], oracle.state[ref])
