"""Check that ordinary CUDA inference graphs and training graphs can coexist."""
import gc

import pytest
import torch

from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.gpu_profiles.inference_graph import InferenceCUDAGraph
from tests.test_graph_single import _Regression, _batch, _eager, _exact

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")


class _ArgmaxGraph:
    def __init__(self, logits):
        self.input = torch.empty_like(logits)
        self.input.copy_(logits)
        stream = torch.cuda.current_stream(logits.device)
        capture_stream = torch.cuda.Stream(device=logits.device)
        capture_stream.wait_stream(stream)
        with torch.cuda.stream(capture_stream), torch.no_grad():
            self.input.argmax()
        self.graph = InferenceCUDAGraph()
        with torch.cuda.graph(self.graph, stream=capture_stream), torch.no_grad():
            self.output = self.input.argmax()
        stream.wait_stream(capture_stream)

    def __call__(self, logits):
        self.input.copy_(logits)
        self.graph.replay()
        return self.output


@pytest.mark.parametrize("inference_first", [True, False])
def test_live_graphs_recapture_and_restore_rng(inference_first):
    logits = torch.arange(4, device="cuda").float()
    samplers = [_ArgmaxGraph(logits) for _ in range(2)]
    models = [_Regression() for _ in range(2)]
    training = [GraphedTrainStep(m, {}, single_backward=True) for m in models]
    ref = _Regression()

    def inference():
        with torch.inference_mode():
            for sampler in samplers:
                assert sampler(logits).item() == 3

    def train():
        for model, step in zip(models, training):
            for i in range(7):
                x, y = _batch(i, rows=3 if i == 5 else 4)
                model.zero_grad(set_to_none=True)
                ref.zero_grad(set_to_none=True)
                _exact(step(x, y, 32), _eager(ref, x, y, 32))
                _exact(model.weight.grad, ref.weight.grad)
            assert step.replays >= 3 and step.fallbacks >= 1

    rng = torch.cuda.get_rng_state()
    if inference_first:
        inference()
    train()
    inference()
    samplers.clear()
    gc.collect()
    samplers.append(_ArgmaxGraph(logits))
    inference()
    train()
    _exact(torch.cuda.get_rng_state(), rng)
    sample = torch.rand(8, device="cuda")
    torch.cuda.set_rng_state(rng)
    _exact(torch.rand_like(sample), sample)
