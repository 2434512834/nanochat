"""Atomic preflight and per-parameter checkpoint semantics for MuonAdamW."""

from copy import deepcopy

import pytest
import torch

from nanochat.optim import MuonAdamW
from nanochat.training_routes.decay import safe_matrix_decay
from nanochat.training_routes.update_watch import watch_updates


def _adam(*params):
    return dict(kind="adamw", params=list(params), lr=.01, betas=(.8, .95),
                eps=1e-8, weight_decay=0.)


def _muon(*params):
    return dict(kind="muon", params=list(params), lr=.02, momentum=.9,
                ns_steps=5, beta2=.9, weight_decay=0.)


def _param(dtype=torch.float32):
    p = torch.nn.Parameter(torch.eye(4, dtype=dtype))
    p.grad = torch.ones_like(p)
    return p


def test_late_muon_group_resolves_constructor_default_before_first_step():
    p, q = _param(), _param()
    opt = MuonAdamW([_adam(p)])
    opt.add_param_group(_muon(q))
    expected = MuonAdamW([_muon(_param())]).param_groups[0]["use_bf16"]
    assert opt.state_dict()["param_groups"][1]["use_bf16"] is expected
    opt.step()
    assert not torch.equal(p, torch.eye(4))
    assert not torch.equal(q, torch.eye(4))
    restored = MuonAdamW([_adam(_param()), _muon(_param())])
    restored.load_state_dict(deepcopy(opt.state_dict()), require_initialized=True)


@pytest.mark.parametrize("kind,field,bad", [
    ("muon", "use_bf16", 1), ("muon", "use_bf16", None),
    ("adamw", "state_dtype", "float16"),
])
def test_late_policy_error_precedes_any_write(kind, field, bad):
    p, q = _param(), _param()
    opt = MuonAdamW([_adam(p)])
    opt.step()
    before, moment = p.detach().clone(), opt.state[p]["exp_avg"].clone()
    opt.add_param_group(_muon(q) if kind == "muon" else _adam(q))
    if bad is None:
        del opt.param_groups[1][field]
    else:
        opt.param_groups[1][field] = bad
    with pytest.raises(ValueError, match="precision policy|state_dtype"):
        opt.step()
    assert opt.last_step_stats is None and q not in opt.state
    assert torch.equal(p, before) and torch.equal(q, torch.eye(4))
    assert opt.state[p]["step"] == 1 and torch.equal(opt.state[p]["exp_avg"], moment)


@pytest.mark.parametrize("partial_import", [False, True])
def test_adam_unequal_moment_ages_resume_exactly(partial_import):
    p, q = _param(), _param()
    if partial_import:
        source = MuonAdamW([_adam(p, q)])
        source.step()
        saved = deepcopy(source.state_dict())
        del saved["state"][1]
        opt = MuonAdamW([_adam(p, q)])
        opt.load_state_dict(saved)
    else:
        opt = MuonAdamW([_adam(p)])
        opt.step()
        opt.add_param_group(_adam(q))
    opt.step()
    assert [opt.state[x]["step"] for x in (p, q)] == [2, 1]
    a, b = (torch.nn.Parameter(x.detach().clone()) for x in (p, q))
    resumed = MuonAdamW([_adam(a, b)] if partial_import else [_adam(a), _adam(b)])
    resumed.load_state_dict(deepcopy(opt.state_dict()), require_initialized=True)
    for original, restored, scale in ((p, a, -.25), (q, b, .5)):
        original.grad = torch.full_like(original, scale)
        restored.grad = original.grad.clone()
    opt.step()
    resumed.step()
    for original, restored in ((p, a), (q, b)):
        assert torch.equal(original, restored)
        assert opt.state[original]["step"] == resumed.state[restored]["step"]
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(opt.state[original][key], resumed.state[restored][key])


@pytest.mark.parametrize("layout", ["same_group", "cross_group", "muon_row"])
def test_duplicate_ids_refused_even_for_partial_import(layout):
    p, q, r = _param(), _param(), _param()
    groups = {"same_group": [_adam(p, q)], "cross_group": [_adam(p), _adam(q)],
              "muon_row": [_adam(p), _muon(q, r)]}
    opt = MuonAdamW(groups[layout])
    opt.step()
    before = opt.state[p]
    saved = deepcopy(opt.state_dict())
    ids = saved["param_groups"][-1]["params"]
    saved["state"].pop(ids[-1], None)
    ids[-1] = 0
    with pytest.raises(ValueError, match="Duplicate.*parameter ID"):
        opt.load_state_dict(saved)
    assert opt.state[p] is before


@pytest.mark.parametrize("kind,dtype,decay", [
    ("adamw", torch.float32, 1 - 1e-9),
    ("muon", torch.float32, 1 - 1e-9),
    ("muon", torch.bfloat16, .999),
])
def test_decay_rounding_rejected_by_schedule_restore_and_step(kind, dtype, decay):
    p, q = _param(), _param(dtype)
    q.grad.zero_()
    group = _muon(q) if kind == "muon" else _adam(q)
    group.update(lr=1., initial_lr=1., weight_decay=decay, matrix=True)
    opt = MuonAdamW([_adam(p), group])
    if kind == "muon":
        assert safe_matrix_decay(opt.param_groups, decay, .01, 1.) == .01
        with pytest.raises(ValueError, match="Unsafe"):
            safe_matrix_decay(opt.param_groups, decay, .01, 1., resume=True)
    else:
        assert safe_matrix_decay(opt.param_groups, decay, .01, 1., resume=True) == decay
    with pytest.raises(ValueError, match="weight decay"):
        opt.load_state_dict(deepcopy(opt.state_dict()))
    with pytest.raises(ValueError, match="weight decay"):
        opt.step()
    assert not opt.state and opt.last_step_stats is None
    assert torch.equal(p, torch.eye(4)) and torch.equal(q, torch.eye(4, dtype=dtype))


def test_tiny_clip_factor_rejected_before_modifying_any_gradient():
    p, q = _param(), _param()
    q.grad.fill_(1e18)
    opt = MuonAdamW([_adam(p), _adam(q)])
    opt.set_gradient_policy(1e-30)
    with pytest.raises(ValueError, match="clip coefficient"):
        opt.step()
    assert opt.last_step_stats is None and not opt.state
    assert torch.equal(p, torch.eye(4)) and torch.equal(q, torch.eye(4))
    assert p.grad.eq(1).all() and q.grad.eq(1e18).all()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_watched_adam_group_clips_all_devices_using_one_norm():
    params = [torch.nn.Parameter(torch.ones(1, device=f"cuda:{i}")) for i in range(2)]
    for param, grad in zip(params, (3., 4.), strict=True):
        param.grad = torch.full_like(param, grad)
    opt = MuonAdamW([_adam(*params)])
    watch_updates(opt)
    opt.set_gradient_policy(2.5)
    opt.step()
    assert opt.last_step_stats["global_grad_norm"] == pytest.approx(5.)
    assert opt.last_step_stats["clip_coefficient"] == pytest.approx(.5)
    for param, grad in zip(params, (1.5, 2.), strict=True):
        assert param.item() < 1.
        assert param.grad.item() == pytest.approx(grad)


@pytest.mark.parametrize("key", ["exp_avg", "exp_avg_sq", "momentum_buffer", "second_momentum_buffer"])
@pytest.mark.parametrize("dtype,source_dtype,magnitude", [
    (torch.float32, torch.float64, 1e39),
    (torch.bfloat16, torch.float32, torch.finfo(torch.float32).max),
])
def test_restore_rejects_moment_overflow_before_mutation(key, dtype, source_dtype, magnitude):
    p = _param(dtype)
    opt = MuonAdamW([_adam(p) if key.startswith("exp") else _muon(p)])
    opt.step()
    before = opt.state[p]
    saved = deepcopy(opt.state_dict())
    saved["state"][0][key] = torch.full_like(before[key], magnitude, dtype=source_dtype)
    with pytest.raises(ValueError, match=key):
        opt.load_state_dict(saved, require_initialized=True)
    assert opt.state[p] is before
    opt.step()
    assert torch.isfinite(p).all() and torch.isfinite(opt.state[p][key]).all()


def test_shared_moments_resume_like_independent_values():
    p, q = _param(), _param()
    opt, ref = MuonAdamW([_adam(p)]), MuonAdamW([_adam(q)])
    opt.step()
    ref.step()
    saved = deepcopy(opt.state_dict())
    slot = saved["state"][0]
    slot["exp_avg_sq"] = slot["exp_avg"].view_as(p)
    opt.load_state_dict(saved, require_initialized=True)
    slot["exp_avg_sq"] = slot["exp_avg"].clone()
    ref.load_state_dict(deepcopy(saved), require_initialized=True)
    for _ in range(3):
        opt.step()
        ref.step()
        assert torch.equal(p, q)
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(opt.state[p][key], ref.state[q][key])
