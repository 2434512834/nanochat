"""Guard the two DSA dispatch limits and compare training updates, not just loss."""
from contextlib import contextmanager
import math
from unittest.mock import patch

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from scripts.training_cli import base_parser


@pytest.fixture(autouse=True)
def _isolated_cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            yield
    finally:
        torch.set_num_threads(threads)


def _model(index_heads=4):
    model = GPT(GPTConfig(n_layer=1, n_head=4, n_kv_head=4, n_embd=64,
                          sequence_len=4097, vocab_size=64, window_pattern="L",
                          dsa_top_k=32, dsa_score_gap=4, dsa_index_heads=index_heads,
                          compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    return model


def test_previously_rejected_block_backend_stays_out_of_production(capsys):
    parser = base_parser()
    args = ["--attention=dsa", "--dsa-top-k=32"]
    for backend in ("compact", "indexed"):
        assert parser.parse_args(args + [f"--dsa-backend={backend}"]).dsa_backend == backend
    assert parser.parse_args(args + ["--full-sequence-backend=torch"]).full_sequence_backend == "torch"
    for old_backend in ("dsa-block", "experimental-indexed", "experimental-compact"):
        with pytest.raises(SystemExit) as error:
            parser.parse_args(args + [f"--full-sequence-backend={old_backend}"])
        assert error.value.code == 2
        assert old_backend in capsys.readouterr().err


def test_full_dsa_compacts_saved_indices_preserving_ties_masks_and_gradients():
    layer = _model().transformer.h[0].attn
    layer.full_sequence_backend = "torch"
    t, heads, dim = 96, layer.index_heads, layer.index_dim
    # Identical keys tie across the top-k boundary. Batch 1 starts a new document halfway.
    inputs = (torch.rand(2, t, heads, dim, requires_grad=True),
              torch.ones(2, t, dim, requires_grad=True),
              torch.rand(2, t, heads, requires_grad=True))
    visible = torch.ones(2, t, t, dtype=torch.bool).tril()
    visible[1, t // 2:, :t // 2] = False
    scores = layer._scores(*inputs, visible)
    expected_ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :layer.top_k]
    expected = scores.gather(-1, expected_ids)

    ids, selected = layer._candidates(*inputs, visible)
    assert ids.untyped_storage().nbytes() == ids.numel() * ids.element_size()
    assert torch.equal(ids, expected_ids) and torch.equal(selected, expected)
    assert torch.equal(ids[1, -1], torch.arange(layer.top_k) + t // 2)
    assert selected[1, t // 2].isfinite().sum() == 1
    upstream = torch.randn_like(expected).masked_fill(~expected.isfinite(), 0)
    reference = torch.autograd.grad(expected, inputs, upstream)
    actual = torch.autograd.grad(selected, inputs, upstream)
    for grad, ref in zip(actual, reference, strict=True):
        assert torch.isfinite(grad).all() and grad.count_nonzero()
        assert torch.equal(grad, ref)


@pytest.mark.parametrize("training,grad_enabled,rows,keys", [
    (False, True, 96, 96), (True, False, 96, 96), (True, True, 64, 64), (True, True, 64, 128),
])
def test_dsa_compacts_indices_only_when_saved_for_backward(training, grad_enabled, rows, keys):
    layer = _model().transformer.h[0].attn.train(training)
    layer.full_sequence_backend = "torch"
    # Supply a sliced permutation. Copy it only when gather saves it for backward.
    indices = torch.arange(keys).expand(1, rows, keys)[..., :layer.top_k]
    iq = torch.rand(1, rows, layer.index_heads, layer.index_dim, requires_grad=True)
    ik = torch.rand(1, keys, layer.index_dim)
    weights = torch.rand(1, rows, layer.index_heads)
    visible = torch.ones(rows, keys, dtype=torch.bool)
    with torch.set_grad_enabled(grad_enabled), patch("nanochat.attention.dsa.stable_indices", return_value=indices):
        ids, _ = layer._candidates(iq, ik, weights, visible)
    assert torch.equal(ids, indices)
    if grad_enabled:
        assert ids.is_contiguous()
        assert ids.untyped_storage().nbytes() == ids.numel() * ids.element_size()
    else:
        assert ids is indices


@pytest.mark.parametrize("batch,heads,t,full", [
    (1, 1, 4096, True), (1, 1, 4097, False),  # length only
    (1, 4, 4096, True),                       # exactly 2**26 score elements
    (2, 4, 2896, True), (2, 4, 2897, False),  # elements only
])
@torch.no_grad()
def test_dsa_dispatch_at_each_independent_limit(batch, heads, t, full):
    model = _model(heads)
    layer = model.transformer.h[0].attn
    layer.full_sequence_backend = "torch"
    assert layer.selector_heads == heads

    class Selected(Exception):
        pass

    def inspect(iq, ik, weights, visible):
        # The backend cutoff must never change the input presented to the selector.
        assert layer.use_full_sequence(batch, t) is full
        assert iq.shape[:3] == (batch, t, heads)
        assert ik.size(1) == t
        assert visible.shape[-2:] == (t, t)
        assert visible[..., 0, 0].all() and not visible[..., 0, 1].any()
        assert visible[..., -1, -1].all()
        raise Selected

    with patch.object(layer, "_select", inspect), pytest.raises(Selected):
        model(torch.randint(64, (batch, t)))


@contextmanager
def _count_gathers(layer):
    calls = []
    gather = layer._gather

    def record(q, k, v, ids, selected):
        calls.append((q.shape[1], k.shape[1]))
        return gather(q, k, v, ids, selected)

    with patch.object(layer, "_gather", record):
        yield calls


def _step(model, optimizer, tokens, targets, docs):
    optimizer.zero_grad(set_to_none=True)
    layer = model.transformer.h[0].attn
    with _count_gathers(layer) as calls:
        loss = model(tokens, targets=targets, document_ids=docs)
        assert torch.isfinite(loss)
        assert calls == [(4097, 4097)]
        loss.backward()
    assert calls == [(4097, 4097)]
    grads = {key: p.grad.clone() for key, p in model.named_parameters() if p.requires_grad}
    assert all(g.isfinite().all() for g in grads.values())
    norm = math.sqrt(math.fsum(g.double().square().sum().item() for g in grads.values()))
    assert norm > 0 and grads["transformer.h.0.attn.c_proj.weight"].count_nonzero()
    before = {k: p.detach().double().clone() for k, p in model.named_parameters()}
    with torch.compiler.set_stance("force_eager"):
        optimizer.step()
    params = {k: p.detach().clone() for k, p in model.named_parameters()}
    updates = {k: v.double() - before[k] for k, v in params.items()}
    assert updates["transformer.h.0.attn.c_proj.weight"].count_nonzero()
    state = optimizer.state_dict()["state"]
    for name in ("exp_avg", "exp_avg_sq", "momentum_buffer", "second_momentum_buffer"):
        tensors = [s[name] for s in state.values() if name in s]
        assert tensors and all(torch.isfinite(x).all() for x in tensors)
        assert any(x.count_nonzero() for x in tensors)
    return dict(loss=loss.detach(), grads=grads, norm=norm, updates=updates, params=params, state=state)


def _compare(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=1e-6, rtol=1e-4,
                                   msg=lambda reason: f"{key}: {reason}")


def test_long_dsa_four_muon_updates_agree_with_forced_gather():
    reference, model = _model(), _model()
    model.load_state_dict(reference.state_dict())
    reference.transformer.h[0].attn.full_sequence_backend = None
    model.transformer.h[0].attn.full_sequence_backend = "torch"
    opts = [m.setup_optimizer() for m in (reference, model)]
    for opt in opts:
        opt.set_gradient_policy(0.1)
    # Include document breaks and the last partial packed document.
    docs = (torch.arange(4097) // 75)[None]
    for _ in range(4):
        x = torch.randint(64, (1, 4098))
        expected, actual = [_step(m, opt, x[:, :-1], x[:, 1:], docs)
                            for m, opt in zip((reference, model), opts)]
        _compare(actual, expected)
    with torch.no_grad():
        _compare({"logits": model(x[:, :-1], document_ids=docs)},
                 {"logits": reference(x[:, :-1], document_ids=docs)})


@pytest.mark.parametrize("field,drift", [("updates", 2.059416e-6), ("state", 6.496906e-6)])
def test_step_gate_rejects_drift_despite_equal_loss_and_close_gradient(field, drift):
    key = "transformer.h.0.attn.c_proj.weight"
    baseline = dict(loss=torch.tensor(5.58), grads={key: torch.zeros(4)},
                    updates={key: torch.zeros(4)}, state={0: {"momentum_buffer": torch.zeros(4)}})
    actual = dict(baseline, grads={key: torch.full((4,), 4.25e-8)})
    _compare(actual, baseline)
    if field == "updates":
        actual[field] = {key: torch.full((4,), drift)}
    else:
        actual[field] = {0: {"momentum_buffer": torch.full((4,), drift)}}
    with pytest.raises(AssertionError, match=field):
        _compare(actual, baseline)
