"""Real replay is mandatory even when a resumed run has no warmup budget."""
import pytest
import torch

from nanochat.gpu_profiles.graph import GraphedTrainStep
from test_graph_single import _Regression, _batch, _eager, _exact

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("remaining", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("required", [True, False])
def test_replay_preserves_rng_and_disconnected_gradients(single, remaining, required):
    class Stochastic(_Regression):
        def forward(self, x, y, loss_reduction):
            return super().forward(torch.nn.functional.dropout(x, .2), y, loss_reduction)

    model, reference = Stochastic(), Stochastic()
    model.require_graph = required
    graph = GraphedTrainStep(model, {}, single_backward=single, preserve_none=True,
                             isolated_warmup=remaining <= 3)
    opt, ref = [torch.optim.AdamW(m.parameters(), lr=.01, weight_decay=.1) for m in (model, reference)]
    for step in range(remaining):
        x, y = _batch(step)
        state = torch.cuda.get_rng_state()
        expected = _eager(reference, x, y, 32)
        end = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(state)
        _exact(graph(x, y, 32), expected)
        _exact(torch.cuda.get_rng_state(), end)
        assert model.unused.grad is None
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            _exact(p.grad, q.grad)
        if single or step % 2 or step == remaining - 1:
            opt.step()
            ref.step()
            assert model.unused not in opt.state
            _exact(model.state_dict(), reference.state_dict())
            _exact(opt.state_dict(), ref.state_dict())
            opt.zero_grad(set_to_none=True)
            ref.zero_grad(set_to_none=True)
    assert graph.warmups == 3 and graph.fallbacks == 0
    assert graph.replays == (remaining if remaining <= 3 else remaining - 3)
