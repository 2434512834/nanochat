"""Regression tests for the verification probes themselves (offline CPU)."""
from argparse import Namespace
import math

import pytest
import torch

from nanochat.model_config import validate_model_config
from scripts.validation import model
from scripts.validation.model_attention import (
    _reference, _summarize, distribution, observed_backend,
)
from scripts.validation.model_inference import logit_parity


@pytest.fixture
def ctx(tmp_path):
    with torch.random.fork_rng(devices=[]):
        yield Namespace(device="cpu", dtype="fp32", seed=42, output=tmp_path, formal=False,
                        lengths=[64], backends="auto,math", warmup=1, steps=2, repeats=1)


@pytest.mark.parametrize("name", list(model.UNSUPPORTED))
def test_unsupported_combinations_are_rejected(ctx, name):
    with pytest.raises(ValueError):
        validate_model_config(model.config(ctx, **model.UNSUPPORTED[name]))


@pytest.mark.parametrize("name", [*model.ARCHITECTURES, *model.FORMAL])
def test_probe_matrix_contains_valid_configs(ctx, name):
    validate_model_config(model.config(ctx, **(model.ARCHITECTURES | model.FORMAL)[name]))


def test_equal_logits_do_not_hide_token_disagreement():
    a = torch.tensor([[[1., 1. + 5e-7]]])
    b = a.flip(-1)
    result = logit_parity(a, b, 1e-6)
    assert result["close_but_different"] == 1
    assert result["examples"] == [dict(position=[0, 0], expected=0, actual=1)]
    assert logit_parity(b, b, 0.)["close_but_different"] == 0
    with pytest.raises(AssertionError):
        logit_parity(a, torch.zeros_like(a), 1e-6)


def test_error_metrics_are_independent_and_never_broadcast():
    result = model.compare(torch.tensor([0., 4.]), torch.tensor([1., 2.]), 2., "diagnostic")
    assert result == pytest.approx(dict(max_abs=2., max_rel=1., relative_l2=1.))
    with pytest.raises(AssertionError):
        model.compare(torch.ones(2), torch.ones(1), 0., "shape")
    with pytest.raises(AssertionError):
        model.compare(torch.empty(0), torch.empty(0), 0., "empty")
    for value in (math.nan, math.inf, -math.inf):
        bad = torch.tensor([value])
        with pytest.raises(AssertionError):
            model.compare(bad, bad, 0., "nonfinite")


def test_reference_gqa_maps_adjacent_heads_and_blocks_future():
    q = torch.zeros(1, 2, 4, 1, dtype=torch.float64, requires_grad=True)
    k = torch.zeros(1, 2, 2, 1, dtype=q.dtype, requires_grad=True)
    v = torch.tensor([[[[2.], [4.]], [[6.], [10.]]]], dtype=q.dtype, requires_grad=True)
    out = _reference(q, k, v)
    assert out[0, :, :, 0].tolist() == [[2., 2., 4., 4.], [4., 4., 7., 7.]]
    out[0, 0, :, 0].sum().backward()
    assert v.grad[0, :, :, 0].tolist() == [[2., 2.], [0., 0.]]


def test_empty_and_ignored_labels_do_not_poison_reference_loss():
    logits = torch.tensor([[0., 0.], [math.inf, math.nan]], requires_grad=True)
    loss = model._loss_reference(logits, torch.tensor([1, -1]))
    assert loss.item() == pytest.approx(math.log(2))
    loss.backward()
    assert logits.grad.tolist() == [[.5, -.5], [0., 0.]]
    assert model._loss_reference(logits, torch.tensor([-1, -1])).item() == 0


def test_latency_population_stats_and_nearest_rank_p95():
    stats = distribution([2., 1., 3.])
    assert stats["p95"] == 3.
    assert stats["median"] == stats["mean"] == 2.
    assert stats["std"] == pytest.approx(math.sqrt(2 / 3))
    assert stats["cv"] == pytest.approx(stats["std"] / 2)
    assert distribution(list(range(1, 21)))["p95"] == 19
    assert distribution([1.])["cv"] == 0.
    for invalid in ([], [0.], [-1., 2.], [math.nan], [math.inf]):
        with pytest.raises(ValueError):
            distribution(invalid)


def test_backend_requires_actual_dispatch_evidence():
    math_op = "aten::_scaled_dot_product_attention_math"
    cpu_op = "aten::_scaled_dot_product_flash_attention_for_cpu"
    assert observed_backend("auto", "sdpa", [cpu_op], [], gpu=False) == "flash"
    assert observed_backend("math", "sdpa", [math_op], [], gpu=False) == "math"
    with pytest.raises(AssertionError, match="fallback"):
        observed_backend("flash", "sdpa", [math_op], ["kernel"], gpu=True)
    with pytest.raises(AssertionError, match="fell back"):
        observed_backend("fa2", "fa2", [math_op], ["flash"], gpu=True)
    with pytest.raises(AssertionError, match="No CUDA activity"):
        observed_backend("math", "sdpa", [math_op], [], gpu=True)
    with pytest.raises(AssertionError, match="No external"):
        observed_backend("fa3", "fa3", [], ["copy"], gpu=True)
    for ops in ([], [math_op, cpu_op]):
        with pytest.raises(AssertionError):
            observed_backend("auto", "sdpa", ops, [], gpu=False)


def test_failed_repeat_never_produces_a_complete_measurement():
    first = dict(request="auto", kv_heads=2, length=64, repeat=0, status="PASS")
    for rows in ([first], [first, first]):
        with pytest.raises(AssertionError):
            _summarize(rows, 2)
    second = dict(first, repeat=1, status="FAIL", reason="fault")
    result = _summarize([first, second], 2)
    assert result["status"] == "FAIL" and not result["metrics"]


@pytest.mark.parametrize("invalid", [{"lengths": []}, {"lengths": [257]}, {"steps": 0}, {"warmup": -1},
                                     {"repeats": 0}, {"backends": "math,math"}, {"backends": "guess"}])
def test_invalid_benchmark_inputs_fail_before_spawn(ctx, invalid, monkeypatch):
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: pytest.fail("unexpected worker"))
    vars(ctx).update(invalid)
    with pytest.raises(ValueError):
        model.attention(ctx)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["gqa", "conditional", "mtp", "attention_gate"])
def test_mini_model_updates_expected_paths(ctx, name):
    result = model._architecture_case(ctx, name, model.ARCHITECTURES[name])
    assert result["status"] == "PASS" and len(result["losses"]) == 2
    assert all(delta > 0 for delta in result["update_l2"].values())


@pytest.mark.slow
def test_cpu_numerics_probe(ctx):
    result = model.numerics(ctx)
    assert result["status"] == "PASS"
    assert result["accumulation"]["supervised_tokens"] == 24
    assert result["optimizer"]["clip"]["clipped"]
    assert result["metrics"]["gradient_norm"] > 0


@pytest.mark.slow
def test_incremental_generation_matches_full_prefix(ctx):
    result = model.inference(ctx)
    assert result["status"] == "PASS", result
    assert all(row["finish_reason"] == "length" for row in result["batch"])
    assert {row["level"] for row in result["generation"]} == set(range(4))
    assert result["metrics"]["close_but_different"] == 0
