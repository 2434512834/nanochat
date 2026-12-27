import pytest
import torch
from torch.nn import functional as F

from experiments.projected_ce import linear_ce
from nanochat.layer_monitor import observe
from nanochat.length_warmup import LengthPlan
from nanochat.offline_mixture import bounded_weights


def test_warmup_real_tail_and_accounting():
    plan = LengthPlan.parse("tokens:0=2048,24576=4096,49152=8192,73728=12288", 12288, 5, 24576)
    x = torch.arange(12288).view(1, -1)
    y = x + 1
    for step in range(5):
        docs = x // 1500
        batch = list(plan.split(step, x, y, docs))
        for k, t in enumerate((x, y, docs)):
            assert torch.equal(torch.cat([r[k].flatten() for r in batch]), t.flatten())
    assert plan.state(5)["input_tokens"] == {"2048": 24576, "4096": 32768, "8192": 16384, "12288": 49152}
    for option in ("steps:0=4", "tokens:0=4,3=8", "steps:0=4,5=8", "steps:0=8,1=4"):
        with pytest.raises(ValueError):
            LengthPlan.parse(option, 8, 4, 16)


def test_spike_monitor_and_bounded_update():
    history = {}
    for i in range(10):
        observe(history, dict(loss=i+1), window=5)
    assert len(history["loss"]["recent"]) == 5
    assert set(observe(history, dict(loss=99, grad=float("nan")))) == {
        "loss/growth", "loss/spike", "grad/nonfinite"}
    weights = bounded_weights(dict(a=1, b=1, bad=1), dict(a=40, b=0, bad=100),
                              dict(a=True, b=True, bad=False), low=.2, high=.8)
    assert weights == pytest.approx(dict(a=.8, b=.2, bad=0))
    with pytest.raises(ValueError):
        bounded_weights(dict(a=1), dict(a=0), dict(a=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
@pytest.mark.parametrize("empty", [False, True])
def test_linear_ce(dtype, reduction, empty):
    torch.manual_seed(104)
    x = torch.randn(2, 17, 64, device="cuda", dtype=dtype, requires_grad=True)
    w = (torch.randn(257, 64, device="cuda", dtype=dtype)/8).requires_grad_()
    y = torch.randint(0, len(w), x.shape[:-1], device="cuda")
    y[:, ::3] = -1
    if empty:
        y.fill_(-1)
    coeff = torch.linspace(.1, 2., y.numel(), device="cuda")
    actual = linear_ce(x, w, y, 9, reduction, coeff)
    z = 15*torch.tanh(F.linear(x.flatten(0, 1), w).float()/15)
    ref = F.cross_entropy(z, y.flatten(), ignore_index=-1, reduction="none")*coeff
    if reduction != "none":
        ref = ref.sum()
    if reduction == "mean":
        ref = ref/coeff[y.flatten() >= 0].sum().clamp_min(1)
    torch.testing.assert_close(actual, ref, atol=5e-4, rtol=5e-4)
    grad = torch.randn_like(ref)
    a, b = [torch.autograd.grad(v, (x, w), grad) for v in (actual, ref)]
    torch.testing.assert_close(a, b, atol=.012, rtol=.025)


def test_fragment_window(tmp_path):
    from nanochat.exposure_audit import ExposureAudit
    row = dict(ref=[0, 0, 0, 0], file="data", input_tokens=8, supervised_tokens=4)
    batch = [[row, dict(row, document_offset=3, overlap_tokens=2)]]
    attempt = dict(packed_refs_by_microbatch=batch, read_refs_by_microbatch=[[]])
    with ExposureAudit(tmp_path/"audit.sqlite", rank=0, run_fingerprint="test") as audit:
        audit.record_step(0, batch, attempts=[attempt, attempt])
        assert audit.fragment_summary() == dict(complete=True, document_starts=1, continuation_chunks=1,
                                                overlap_chunks=1, overlap_tokens=2, retries=1)
        audit.rewind(0)
        assert audit.fragment_summary()["document_starts"] == 0
