import pytest
import torch
from importlib.util import find_spec

from scripts.audit_attention_consistency import errors, paired
from scripts.audit_dense_oracle import dense
from scripts.audit_fla_chunk_precision import scan
from scripts.bench_full_sequence import compare_evidence, compare_gradients


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_formal_gradient_gate_rejects_matching_nonfinite(value):
    vector = torch.tensor([value])
    with pytest.raises(ValueError, match="Nonfinite gradient for p"):
        compare_gradients({"p": vector}, {"p": vector.clone()})


@pytest.mark.parametrize("field", ["logits", "loss", "updated p"])
def test_formal_evidence_rejects_matching_infinity(field):
    good, bad = torch.ones(1), torch.full((1,), float("inf"))
    sample = (bad if field == "logits" else good, bad if field == "loss" else good,
              {"p": good}, {"p": bad if field == "updated p" else good})
    with pytest.raises(ValueError, match=f"Nonfinite {field}"):
        compare_evidence(sample, sample)


def test_formal_evidence_rejects_missing_update():
    value = torch.ones(1)
    sample = (value, value, {"p": value}, {"p": value})
    with pytest.raises(ValueError, match="Updated parameter names"):
        compare_evidence(sample, (*sample[:3], {}))


def test_equal_numel_shape_mismatch_rejected():
    with pytest.raises(ValueError, match="Shape mismatch"):
        errors(torch.ones(3, 2), torch.ones(2, 3), 0, 0)


def test_nonfinite_coordinates_and_finite_outliers_are_both_counted():
    a = torch.tensor([0.0, 2.0, float("inf")])
    row = errors(a, torch.tensor([0.0, 3.0, float("inf")]), 0.0, 0.0, coordinates=True)
    assert row["outside_flat_indices"] == [1, 2]
    assert row["nonfinite_count"] == 1 and row["outside"] == 2


def test_missing_eager_hook_rejected():
    left = dict(metrics={"graph_replays": 0}, layer_shapes={"q": [[1, 2, 3]]})
    right = dict(metrics={"graph_replays": 0}, layer_shapes={})
    with pytest.raises(ValueError, match="layer observations"):
        paired({1: left}, {1: right})


def test_large_quantile_limit():
    d = torch.zeros(2**24 + 1, device="cpu", dtype=torch.uint8)
    d[-1] = 1
    row = errors(torch.zeros_like(d), d, 0, 0)
    assert row["outside"] == 1 and row["p999"] == 0


def test_oracles_finite_differences():
    rng = torch.Generator().manual_seed(211)

    def sample(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=rng).requires_grad_()

    q, k, v = [sample(1, 3, 1, 2) for _ in range(3)]
    assert torch.autograd.gradcheck(lambda *xs: dense(*xs, torch.arange(3)), (q, k, v))
    rest = (sample(1, 3, 1, 2), sample(1, 3, 1), sample(1, 1, 2, 2))
    assert torch.autograd.gradcheck(scan, (q, k, v, *rest))


@pytest.mark.skipif(not torch.cuda.is_available() or find_spec("fla") is None, reason="requires CUDA FLA")
def test_normalization_candidate_preserves_forward_and_small_radial_gradient():
    from fla.modules.norm.l2norm import l2norm
    from scripts.audit_delta_frontend import fla_norm_saved_fp32

    gen = torch.Generator(device="cuda").manual_seed(241)
    x = (torch.randn(2, 9, 2, 64, generator=gen, device="cuda") * 0.001).bfloat16().requires_grad_()
    upstream = torch.randn(x.shape, generator=gen, device="cuda").bfloat16()
    result = fla_norm_saved_fp32(x)
    assert torch.equal(result, l2norm(x))
    ref = x.detach().double().requires_grad_()
    normalized = ref * (ref.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    (grad,) = torch.autograd.grad(result, x, upstream)
    (expected,) = torch.autograd.grad(normalized, ref, upstream.double())
    torch.testing.assert_close(grad.double(), expected, atol=0.001, rtol=0.05)
