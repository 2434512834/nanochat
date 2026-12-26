"""Stage AdamW must reject invalid state before replacing live moments."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from nanochat.training_routes.stage_optimizer import make_optimizer


@pytest.mark.parametrize("kind", ["adamw", "cpu-adamw"])
@pytest.mark.parametrize("bad", ["exp_avg", "exp_avg_sq", "step", "params", "alias", "betas", "maximize"])
def test_stage_adamw_preflight(kind, bad):
    model = torch.nn.Linear(2, 2, bias=False)
    model.register_parameter("unused", torch.nn.Parameter(torch.ones_like(model.weight)))
    opt = make_optimizer(model, SimpleNamespace(optimizer=kind, lr=.01))
    model.weight.grad = torch.ones_like(model.weight)
    opt.step()
    saved = deepcopy(opt.state_dict())
    opt.load_state_dict(deepcopy(saved))  # unused parameters need no moments
    broken = deepcopy(saved)
    row = broken["state"][0]
    if bad in ("betas", "maximize"):
        broken["param_groups"][0][bad] = (1., .999) if bad == "betas" else True
    elif bad == "alias":
        row["exp_avg_sq"] = row["exp_avg"]
    elif bad == "params":
        broken["param_groups"][0]["params"][1] = 0
    elif bad == "exp_avg":
        row[bad] = torch.full_like(row[bad], 1e39, dtype=torch.float64)
    else:
        row[bad].fill_(-1 if bad == "exp_avg_sq" else torch.inf)
    with pytest.raises(ValueError, match="AdamW"):
        opt.load_state_dict(broken)
    torch.testing.assert_close(opt.state_dict(), saved, rtol=0, atol=0)
    before = model.weight.detach().clone()
    opt.step()
    assert torch.isfinite(model.weight).all() and not torch.equal(model.weight, before)


@pytest.mark.parametrize("kind", ["adamw", "cpu-adamw"])
@pytest.mark.parametrize("dtype,age", [(torch.bfloat16, 256), (torch.float16, 2048), (torch.float32, 2**24)])
def test_stage_adamw_counter_must_advance(kind, dtype, age):
    model = torch.nn.Linear(2, 2, bias=False)
    opt = make_optimizer(model, SimpleNamespace(optimizer=kind, lr=.01))
    model.weight.grad = torch.ones_like(model.weight)
    opt.step()
    good = deepcopy(opt.state_dict())
    bad = deepcopy(good)
    step = bad["state"][0]["step"] = torch.tensor(age, dtype=dtype)
    assert torch.equal(step + 1, step)
    with pytest.raises(ValueError, match="AdamW.*step"):
        opt.load_state_dict(bad)
    torch.testing.assert_close(opt.state_dict(), good, rtol=0, atol=0)
