"""Response boundaries, frozen references and bounded preference projections."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from nanochat.stage_prefetch import pair_tensors
from nanochat.training_routes.agent_examples import StageExample
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.preference import kto_feedback


class _Policy(torch.nn.Module):
    def __init__(self, width=7):
        super().__init__()
        self.config = SimpleNamespace(experts=0)
        self.embed = torch.nn.Embedding(32, width)
        self.head = torch.nn.Linear(width, 32, bias=False)
        self.inputs, self.rows = [], []

    def forward(self, ids, logits_mode=None):
        self.inputs.append(ids.tolist())
        states = self.embed(ids).cumsum(1) / 3
        return states if logits_mode == "hidden" else self._project_logits(states)

    def _project_logits(self, states):
        self.rows.append(states.numel() // self.embed.embedding_dim)
        return self.head(states)


PAIR = [([1, 2, 3, 4, 5, 6, 7, 8, 9], [-100, -100, 4, 5, -100, -100, 8, 9, 31]),
        ([1, 2, 3, 10, 11, 12], [-100, -100, 10, -100, 12, 31])]


def _options(kind, **changes):
    return SimpleNamespace(**(dict(preference=kind, beta=.4, simpo_margin=.5, skip_prompt_logits=False,
                                  loss_chunk_size=3, flat_completion_ce=False) | changes))


@pytest.mark.parametrize("kind", ["dpo", "ipo", "orpo", "simpo", "kto"])
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_chunked_pair_matches_dense_and_replays_only_heads(kind, flat, batch):
    torch.manual_seed(981)
    policy = _Policy()
    reference = None if kind in ("simpo", "orpo") else _Policy(9).eval().requires_grad_(False)
    args = _options(kind, batch_preference_pairs=batch, flat_completion_ce=flat, skip_prompt_logits=flat)
    if batch and kind == "kto":
        with pytest.raises(ValueError, match="Batched preference"):
            make_objective("dpo", policy, reference, args, "cpu")
        return
    dense = deepcopy(policy)
    baseline = make_objective("dpo", dense, reference, _options(kind, loss_chunk_size=0), "cpu")
    expected = baseline(PAIR)
    expected[0].backward()
    if reference is not None:
        reference.inputs.clear()
        reference.rows.clear()

    obj = make_objective("dpo", policy, reference, args, "cpu")
    saved = []

    def pack(t):
        saved.append(t.shape)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        actual = obj(PAIR, pair_tensors(PAIR))
    # The first block of the rejected response can share a projection with
    # the end of the chosen response. Scores still have separate denominators.
    widths = [3, 3, 2] if batch else [3, 2, 3]
    assert policy.rows == widths
    assert not any(32 in shape for shape in saved)
    assert not actual[1].requires_grad
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=4e-6)
    actual[0].backward()
    assert len(policy.rows) > len(widths) and max(policy.rows) == 3
    assert len(policy.inputs) == (1 if batch else 2)
    assert policy.inputs[0][0] == PAIR[0][0]
    if reference is not None:
        assert reference.inputs == policy.inputs
        assert reference.rows[:len(widths)] == widths and max(reference.rows) == 3
        assert all(p.grad is None for p in reference.parameters())
    for p, q in zip(policy.parameters(), dense.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=3e-6)
    for net in (policy, dense):
        torch.optim.SGD(net.parameters(), lr=.1).step()
    torch.testing.assert_close(policy.state_dict(), dense.state_dict(), rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("positive", [False, True])
def test_unary_kto_clamps_once_and_keeps_reference_frozen(positive):
    torch.manual_seed(256)
    policy, reference = _Policy(), _Policy(6)
    example = StageExample([PAIR[0]], dict(desirable=positive))
    dense = deepcopy(policy)
    expected = make_objective("dpo", dense, reference, _options("kto", loss_chunk_size=0), "cpu")(example)
    actual = make_objective("dpo", policy, reference, _options("kto", loss_chunk_size=1), "cpu")(example)
    assert policy.rows == [1] * 5
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    expected[0].backward()
    actual[0].backward()
    for p, q in zip(policy.parameters(), dense.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5)
    assert all(p.grad is None for p in reference.parameters())


@pytest.mark.parametrize("kind", ["dpo", "ipo"])
@torch.no_grad()
def test_chunked_reference_cache_and_empty_spans(kind):
    policy, reference = _Policy(), _Policy().eval().requires_grad_(False)
    obj = make_objective("dpo", policy, reference, _options(kind, reference_cache_size=2), "cpu")
    first = obj(PAIR)
    torch.testing.assert_close(obj(PAIR, pair_tensors(PAIR)), first)
    assert reference.rows == [3, 2, 3]
    assert policy.rows == reference.rows * 2
    with pytest.raises(ValueError, match="no supervised targets"):
        obj([([1, 2], [-100, -100]), PAIR[1]])
    with pytest.raises(ValueError, match="lengths differ"):
        obj([([1, 2], [31]), PAIR[1]])
    for size in (-1, True):
        with pytest.raises(ValueError, match="Preference chunk"):
            make_objective("dpo", policy, reference, _options(kind, loss_chunk_size=size), "cpu")


def test_kto_infinite_kl_cannot_be_hidden_by_sigmoid():
    p = torch.zeros(1, 1, 2)
    q = torch.tensor([[[0., -torch.inf]]])
    loss, _ = kto_feedback(p, q, torch.tensor([[0]]), True, .5)
    assert not torch.isfinite(loss)


@pytest.mark.parametrize("kind", ["simpo", "orpo"])
@pytest.mark.parametrize("size", [0, 2])
def test_infinite_rejected_nll_cannot_look_like_a_perfect_win(kind, size):
    class NonfiniteRejected(_Policy):
        def _project_logits(self, states):
            logits = super()._project_logits(states)
            logits[..., 12] = -torch.inf  # Token 12 is supervised only on the rejected side.
            return logits

    obj = make_objective("dpo", NonfiniteRejected(), None, _options(kind, loss_chunk_size=size), "cpu")
    loss, gap = obj(PAIR)
    assert not torch.isfinite(loss) and not torch.isfinite(gap)
