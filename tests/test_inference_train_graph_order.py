import gc

import pytest
import torch

from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.reasoning.instruction_sampling import GraphSample
from tests.test_graph_single import _Regression, _batch, _eager, _exact

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")


@pytest.mark.parametrize("inference_first", [True, False])
def test_live_graphs_recapture_and_restore_rng(inference_first):
    transitions = torch.zeros(4, 8, device="cuda", dtype=torch.uint8)
    logits = torch.arange(4, device="cuda").float()
    state = torch.tensor([0, 0, 1, 1, 8, 7], device="cuda")
    samplers = [GraphSample(transitions) for _ in range(2)]
    models = [_Regression() for _ in range(2)]
    training = [GraphedTrainStep(m, {}, single_backward=True) for m in models]
    ref = _Regression()

    def inference():
        with torch.inference_mode():
            for sampler in samplers:
                assert sampler(logits, transitions, state)[0].item() == 3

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
    samplers.append(GraphSample(transitions))
    inference()
    train()
    _exact(torch.cuda.get_rng_state(), rng)
    sample = torch.rand(8, device="cuda")
    torch.cuda.set_rng_state(rng)
    _exact(torch.rand_like(sample), sample)


def test_greedy_graph_reuses_inference_cache_from_no_grad():
    transformers = pytest.importorskip("transformers")
    from nanochat.qwen_inference import GreedyGraph

    config = transformers.Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                      head_dim=32, max_position_embeddings=32, attention_dropout=0.)
    config._attn_implementation = "sdpa"
    model = transformers.Qwen3ForCausalLM(config).eval().cuda().to(torch.bfloat16)
    ids = torch.tensor([[3, 5, 8]], device="cuda")
    graph = GreedyGraph(model, 16)
    with torch.inference_mode():
        graph.generate(ids, 3, [])
    with torch.no_grad():
        short = ids[:, :2]
        assert graph.generate(short, 3, []) == GreedyGraph(model, 16).generate(short, 3, [])
