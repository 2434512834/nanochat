"""Exercise both Dynamo callback ABIs and the eager path on a CUDA device."""
from unittest.mock import patch

import pytest
import torch

from nanochat import optim
from nanochat.training_stats import CompileTimer


def test_timer_pytorch25_and_newer():
    timer = CompileTimer()
    with patch("nanochat.training_stats.time.perf_counter", side_effect=[1., 3., 4., 7.]):
        timer.start()
        timer.stop()
        timer.start(object())
        timer.stop(object())
    assert timer.seconds == 5.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host/device scalar regression needs CUDA")
@pytest.mark.parametrize("bf16", [False, True])
def test_eager_host_coefficients_match_device_lerp(bf16):
    if bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    # Call undecorated kernels. Torch 2.5's Tensor lerp_ overload rejects a host weight.
    adam = getattr(optim.adamw_step_fused, "__wrapped__", optim.adamw_step_fused)
    muon = getattr(optim.muon_step_fused, "__wrapped__", optim.muon_step_fused)
    g = torch.linspace(-1., 1., 96, device="cuda").reshape(2, 8, 6)
    host = lambda *vals: [torch.tensor(x, dtype=torch.float32, device="cpu") for x in vals]

    def compute():
        param = torch.ones_like(g, dtype=torch.bfloat16 if bf16 else torch.float32)
        a, b = torch.zeros_like(g), torch.zeros_like(g)
        m, v, w = torch.zeros_like(g), torch.zeros_like(g[:, :, :1]), torch.ones_like(g)
        for t in (1, 2):
            adam(param, g / t, a, b, *host(t, .04, .9, .96, 1e-8, .02))
            muon(g / t, w, m, v, *host(.95, .03, .04, .97), 3, -1, bf16)
        assert not torch.equal(param, torch.ones_like(param))
        assert not torch.equal(w, torch.ones_like(w))
        return param, a, b, m, v, w

    actual = compute()
    # Independent tensor-overload reference. Move only the already rounded coefficient.
    with patch.object(optim, "_lerp_weight", lambda target, coef: coef.to(target.device)):
        expected = compute()
    for x, y in zip(actual, expected):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x, y, atol=0, rtol=0)
