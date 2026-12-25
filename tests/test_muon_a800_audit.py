"""Guard the offline A800 audit's accounting and non-finite rejection."""

import pytest
import torch

from nanochat.optim import NonFiniteGradientError
from scripts.muon_report import compare, samples
from scripts.muon_stage_audit import CHUNKS, new_opt
from scripts.verify_muon_chunk import rates


def test_benchmark_excludes_warmup_but_retains_peak():
    events = [
        {
            "seconds": t,
            "valid": 100,
            "tps": 100 / t,
            "allocated": mem * 2**20,
            "reserved": 9 * 2**20,
            "optimizer_ms": 10,
        }
        for t, mem in [(20, 8), (1, 4), (3, 4)]
    ]
    row = rates(events, 1)
    assert row["effective_tps"] == 50
    assert row["optimizer_pct"] == pytest.approx(0.5)
    assert row["allocated_mib"] == 8
    with pytest.raises(ValueError):
        rates(events, 3)


def test_cuda_peak_is_not_allocator_reservation():
    a = {
        "chunk": 0,
        "status": "OK",
        "valid": 50,
        "tokens": 64,
        "steps": 2,
        "allocated_mib": 4096,
        "reserved_mib": 8000,
        "effective_tps": 25,
    }
    b = dict(a, chunk=4, allocated_mib=3072, effective_tps=24)
    compare([a, b])
    assert b["saved_gib"] == 1
    assert b["speed_delta_pct"] == pytest.approx(-4)
    with pytest.raises(ValueError, match="supervision"):
        compare([a, dict(b, valid=51)])


def test_device_clock_offset(tmp_path):
    f = tmp_path / "gpu.csv"
    f.write_text(
        "timestamp,memory,util,power,temp\n"
        "1970/01/01 08:00:01.125, 42 MiB, 30 %, 22.0 W, 31\n"
    )
    assert samples(f, "+0800") == [(1.125, 42.0, 30.0, 22.0, 31.0)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_tail_is_atomic(chunk, bad):
    values = torch.ones(5, 32, 64, device="cuda")
    grad = values.clone()
    grad[-1, 0, 0] = bad
    params, opt = new_opt(values, grad, chunk, True, 5)
    with pytest.raises(NonFiniteGradientError):
        opt.step()
    assert not opt.state
    assert torch.equal(values, torch.stack(params))
