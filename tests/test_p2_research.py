import pytest
import torch

from nanochat.ngram_embedding import MultiScaleNgramEmbedding
from nanochat.latent_moe import LatentMoE
from nanochat.adaptive_compute import adaptive_refine
from nanochat.attention.compression import compress_history
from nanochat.attention.index_reuse import select_indices


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return request.param


def test_scales(device):
    m = MultiScaleNgramEmbedding(101, 8, 4).to(device)
    ids = torch.arange(8, device=device)[None]
    y = m(ids, ids == 4)
    for i in (0, 4):
        torch.testing.assert_close(y[:, i:i+4], m(ids[:, i:i+4]))
    y.sum().backward()
    assert [t.weight.grad.sum().item() for t in m.tables] == [48, 32, 16]


@pytest.mark.parametrize("k", [1, 2])
def test_sparse(device, k):
    m = LatentMoE(8, 4, top_k=k).to(device)
    calls = []
    for expert in m.experts:
        expert.register_forward_hook(lambda mod, args, out: calls.append(len(out)))
    x = torch.randn(2, 5, 8, device=device)
    y = m(x)
    assert sum(calls) == 10 * k
    y.square().mean().backward()
    assert m.router.weight.grad.abs().sum() > 0
    z = m.down(x)
    p = m.router(z).softmax(-1)
    w, idx = p.topk(k)
    gate = torch.zeros_like(p).scatter(-1, idx, w)
    dense = sum(e(z) * gate[..., i:i+1] for i, e in enumerate(m.experts))
    torch.testing.assert_close(y, m.up(dense))


def test_exit(device):
    calls = []

    def step(x):
        calls.append(len(x))
        return x + 1

    x = torch.tensor([0., 1., -5.], device=device)
    y, counts = adaptive_refine(x, step, lambda t: (t >= 2).float(), 3)
    assert calls == [3, 2, 1]
    assert counts.tolist() == [2, 1, 3]
    assert y.tolist() == [2, 2, -2]


def test_history(device):
    x = torch.arange(7., device=device).reshape(1, 7, 1)
    values, ends = compress_history(x)
    assert values.flatten().tolist() == [0.5, 2.5, 4.5, 1.5]
    for t in range(7):
        changed = x.clone()
        changed[:, t+1:] += 100
        torch.testing.assert_close(values[:, ends <= t], compress_history(changed)[0][:, ends <= t])
        assert compress_history(x[:, :t+1])[0].size(1) == (ends <= t).sum()


def test_reuse(device):
    calls = []

    def select(q, n):
        calls.append(n)
        return torch.tensor([n-1], device=device)

    q = torch.ones(1, 8, device=device)
    state = None
    for query, n in [(q, 3), (q, 4), (q, 5), (-q, 6), (-q, 2)]:
        idx, state = select_indices(query, n, select, state, max_age=1)
        assert idx.item() == calls[-1] - 1
    assert calls == [3, 5, 6, 2]
