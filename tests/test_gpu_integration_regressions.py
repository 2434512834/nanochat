from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.attention.qsa_index import _SelectedScores
from nanochat.attention.selection import stable_indices
from nanochat.gpt_compile import compile_gpt
from nanochat.gpu_profiles.execution_mode import resolve_execution_args
from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.gpu_profiles.loss import fused_ce_request
from nanochat.gpu_profiles.stage_graph import configure_stage_execution
from scripts.chat_sft_core import ConversationPacker, resolve_sft_packing_policy
from scripts.sft_admission import prepare_examples


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


@pytest.mark.parametrize("device", devices)
def test_masked_compact_dsa_slots_do_not_contaminate_sdpa(device):
    layer = SimpleNamespace(head_dim=4, _selected_bias=DeepSeekSparseAttention._selected_bias)
    query = torch.ones(1, 1, 1, 4, device=device, requires_grad=True)
    keys = torch.ones(1, 2, 1, 4, device=device)
    keys[:, 1] = torch.nan
    keys.requires_grad_()
    values = torch.tensor([[[[1., 2., 3., 4.]], [[torch.inf, 0., 0., 0.]]]],
                          device=device, requires_grad=True)
    ids = torch.tensor([[[0, 1]]], device=device)
    scores = torch.tensor([[[0., -torch.inf]]], device=device)
    result = DeepSeekSparseAttention._gather(layer, query, keys, values, ids, scores)
    torch.testing.assert_close(result, values[:, :1])
    result.sum().backward()
    torch.testing.assert_close(keys.grad[:, 1], torch.zeros_like(keys.grad[:, 1]))
    torch.testing.assert_close(values.grad[:, 1], torch.zeros_like(values.grad[:, 1]))
    assert query.grad.isfinite().all()


@pytest.mark.parametrize("device", devices)
def test_inactive_qsa_query_has_zero_selected_gradients(device):
    query = torch.full((1, 1, 1, 4), torch.inf, device=device, requires_grad=True)
    keys = torch.ones((1, 2, 4), device=device, requires_grad=True)
    ids = torch.tensor([[[0, 1]]], device=device)
    active = torch.zeros((1, 1, 1, 2), device=device, dtype=torch.bool)
    _SelectedScores.apply(query, keys, ids, active, torch.zeros((1, 1, 2), device=device)).sum().backward()
    for gradient in (query.grad, keys.grad):
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))


@pytest.mark.parametrize("device", devices)
def test_long_top_k_matches_stable_sort_for_nan_inf_and_ties(device):
    columns = 8195 if device == "cuda" else 519
    rows = torch.zeros(3, columns, device=device)
    rows[0, [4, 20, 30, 55, 75]] = torch.nan
    rows[0, 100] = torch.inf
    rows[1, [2, 40]] = torch.nan
    rows[1, [16, 150, 240]] = torch.inf
    rows[1, 160] = -torch.inf
    rows[2, [6, 70]] = 2.
    expected = rows.argsort(dim=-1, descending=True, stable=True)[:, :4]
    assert torch.equal(stable_indices(rows, 4), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_dsa_selected_backward_ignores_masked_nonfinite_keys():
    from nanochat.attention.sparse_cuda import SelectDSA

    query = torch.ones(1, 32, 4, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    keys = torch.ones(1, 32, 32, dtype=query.dtype, device=query.device)
    keys[:, 1:] = torch.nan
    keys.requires_grad_()
    weights = torch.ones(1, 32, 4, dtype=query.dtype, device=query.device, requires_grad=True)
    visible = torch.zeros(32, 32, dtype=torch.bool, device=query.device)
    visible[:, 0] = True
    _, values = SelectDSA.apply(query, keys, weights, visible, 32, True)
    assert values[..., 0].isfinite().all() and values[..., 1:].isneginf().all()
    values[..., 0].sum().backward()
    torch.testing.assert_close(keys.grad[:, 1:], torch.zeros_like(keys.grad[:, 1:]))
    assert keys.grad[:, 0].isfinite().all() and query.grad.isfinite().all() and weights.grad.isfinite().all()


def test_shared_sft_admission_rejects_bad_tokens_and_bad_resume_cursor(tmp_path):
    data = [([10, 9, 11], [0, 1, 1]), ([10, 99, 11], [0, 1, 1]), ([10, 9, 8], [0, 1, 1])]
    packer = ConversationPacker(data, lambda value: value, 10, 6, 1, vocab_size=16, assistant_end=11)
    assert packer.prepare_example(1) == (None, "invalid_tokens")
    assert packer.prepare_example(2) == (None, "no_complete_reply")
    store = prepare_examples(packer, tmp_path, {"test": "bounded-tokens"})
    try:
        assert store.plan["accepted_examples"] == 1
        assert store.get(1) == (None, "invalid_tokens")
    finally:
        store.close()
    with pytest.raises(ValueError, match="data cursor"):
        packer.load_state_dict(packer.state_dict() | {"cursor": -1})


def test_execution_aliases_explicit_graph_and_compile_lifetime(monkeypatch):
    args = Namespace(execution_mode="cuda-graph", cuda_graph=None)
    resolve_execution_args(args, base=True, argv=[])
    assert args.execution_mode == "graph" and args.cuda_graph == "on"
    stage = Namespace(execution_mode=None, cuda_graph="on")
    resolve_execution_args(stage, argv=["--cuda-graph=on"])
    with pytest.raises(ValueError, match="requires one CUDA rank"):
        configure_stage_execution(torch.nn.Identity(), stage, "cpu")
    module = torch.nn.Linear(2, 2)
    compiled = compile_gpt(module, backend="eager")
    assert compile_gpt(compiled, backend="eager") is compiled
    with pytest.raises(ValueError, match="different options"):
        compile_gpt(compiled, backend="inductor")
    monkeypatch.setenv("NANOCHAT_FUSED_CE", "0")
    assert fused_ce_request() == "off" and fused_ce_request("on") == "on"
    assert resolve_sft_packing_policy("bfd") == "best_fit"
    assert resolve_sft_packing_policy("best_fit", saved="bfd") == "bfd"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_resumed_graph_can_replay_its_first_real_microbatch():
    class LossModel(torch.nn.Module):
        attention_backend = "sdpa"

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, device="cuda"))

        def forward(self, x, y, *, loss_reduction):
            return ((x * self.weight - y) ** 2).sum()

    model = LossModel()
    graph = GraphedTrainStep(model, {}, single_backward=True, eager_warmups=0)
    x = torch.full((1, 4), 2., device="cuda")
    y = torch.ones_like(x)
    assert graph(x, y, 1).item() == 4
    assert graph.replays == 1 and graph.warmups == 3 and graph.offset_capacity is None
    torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 4))
    model.zero_grad(set_to_none=True)
    model.require_graph = True
    different_stride = torch.stack((x, x), dim=-1)[..., 0]
    with pytest.raises(RuntimeError, match="stride"):
        graph(different_stride, y, 1)
