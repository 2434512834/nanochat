"""BASE optimizer policies and shared optimizer write diagnostics."""

from copy import deepcopy
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.checkpoint_resume import validate_base_matrix_schedule
from nanochat.training_routes.decay import base_muon_momentum
from nanochat.training_routes.update_watch import watch_updates


def test_base_full_adamw_updates_all_trainable_groups_like_torch_adamw():
    torch.manual_seed(42)
    model = GPT(GPTConfig(n_layer=2, n_embd=32, n_head=1, n_kv_head=1, sequence_len=8,
                          vocab_size=128, window_pattern="L", compute_dtype="float32"))
    model.init_weights()
    model.transformer.h[0].mlp.c_proj.weight.requires_grad_(False)
    frozen = model.transformer.h[0].mlp.c_proj.weight.detach().clone()
    optimizer = model.setup_optimizer(matrix_optimizer="adamw", adamw_matrix_lr=.003,
                                      adamw_matrix_weight_decay=.2, embedding_lr=.003,
                                      unembedding_lr=.003, scalar_lr=.005)
    matrices, = (group for group in optimizer.param_groups if group.get("matrix"))
    assert matrices["lr"] == .003 and matrices["weight_decay"] == .2
    assert (matrices["betas"], matrices["eps"], matrices["state_dtype"]) == ((.9, .95), 1e-8, "float32")
    assert all(group["kind"] == "adamw" for group in optimizer.param_groups)
    assert {p for group in optimizer.param_groups for p in group["params"]} == {
        p for p in model.parameters() if p.requires_grad
    }
    reference_params = {p: torch.nn.Parameter(p.detach().clone())
                        for group in optimizer.param_groups for p in group["params"]}
    reference = torch.optim.AdamW([
        {**{k: group[k] for k in ("lr", "betas", "eps", "weight_decay")},
         "params": [reference_params[p] for p in group["params"]]}
        for group in optimizer.param_groups
    ], foreach=False)
    x = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 8))
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        model(x, y).backward()
        for p, clone in reference_params.items():
            clone.grad = p.grad.detach().clone()
        if step == 1:
            for mixed, torch_group in zip(optimizer.param_groups, reference.param_groups, strict=True):
                mixed["lr"] = torch_group["lr"] = 0
        optimizer.step()
        reference.step()
        for p, clone in reference_params.items():
            torch.testing.assert_close(p, clone, atol=1e-7, rtol=2e-6)
            assert optimizer.state[p]["step"] == int(reference.state[clone]["step"]) == step + 1
            for slot in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(optimizer.state[p][slot], reference.state[clone][slot],
                                           atol=1e-8, rtol=2e-6)
        if step == 1:
            restored = model.setup_optimizer(matrix_optimizer="adamw")
            restored.load_state_dict(deepcopy(optimizer.state_dict()), require_initialized=True)
            optimizer = restored
            for mixed, torch_group in zip(optimizer.param_groups, reference.param_groups, strict=True):
                mixed["lr"] = torch_group["lr"] = mixed["initial_lr"]
    torch.testing.assert_close(model.transformer.h[0].mlp.c_proj.weight, frozen, atol=0, rtol=0)
    muon = model.setup_optimizer()
    with pytest.raises(ValueError, match="group count|group kind|matrix group role"):
        muon.load_state_dict(optimizer.state_dict())


def test_base_adamw_checkpoint_matrix_policy_is_versioned():
    assert validate_base_matrix_schedule({}, {}) == "muon"
    config = dict(matrix_optimizer="adamw", adamw_matrix_lr=.0003, adamw_matrix_weight_decay=.1)
    schedule = dict(matrix_optimizer="adamw", muon_momentum_schedule=None, effective_adamw_decay=.1,
                    weight_decay_scaled=.1)
    with pytest.raises(ValueError, match="historical full-parameter AdamW"):
        validate_base_matrix_schedule(config, schedule)
    schedule["adamw_matrix_policy"] = "base-adamw-v1"
    assert validate_base_matrix_schedule(config, schedule) == "adamw"
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_base_matrix_schedule(dict(config, matrix_optimizer="muon"), schedule)


@pytest.mark.parametrize("field", ["config", "schedule"])
def test_base_checkpoint_rejects_historical_enabled_muon_chunk(field):
    options = {"config": {}, "schedule": {}}
    options[field]["muon_update_chunk"] = 0
    assert validate_base_matrix_schedule(**options) == "muon"
    options[field]["muon_update_chunk"] = 4
    with pytest.raises(ValueError, match="removed Muon Update Chunk"):
        validate_base_matrix_schedule(**options)


@pytest.mark.parametrize("steps", [401, 500])
def test_short_muon_ramp_meets_decay_without_a_second_transition(steps):
    start = steps - round(steps * 0.65)
    values = [base_muon_momentum(i, steps, 0.65) for i in range(steps)]
    assert values[0] == 0.85
    assert values[start] == 0.97
    assert values[-1] == pytest.approx(0.90 + 0.07 / (steps - start))
    for i in range(1, steps):
        expected = 0.12 / start if i <= start else -0.07 / (steps - start)
        assert values[i] - values[i - 1] == pytest.approx(expected)


def test_muon_long_run_keeps_400_step_ramp():
    expected = {0: 0.85, 399: 0.9697, 400: 0.97, 1750: 0.97, 4999: 0.90 + 0.07 / 3250}
    for step, momentum in expected.items():
        assert base_muon_momentum(step, 5000, 0.65) == pytest.approx(momentum)
    assert base_muon_momentum(400, 5000, 0.0) == 0.97


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_muon_full_warmdown_keeps_initial_update(steps):
    values = [base_muon_momentum(i, steps, 1.0) for i in range(steps)]
    assert values[0] == 0.85
    assert all(0.90 <= value <= 0.97 for value in values[1:])


@pytest.mark.parametrize("first,second", [
    ("cpu", "cpu"),
    pytest.param("cpu", "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("cuda:0", "cuda:1", marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")),
])
def test_watch_updates_combines_devices_and_warns_once_per_stalled_group(first, second):
    def parameter(device, initial=1.0):
        p = torch.nn.Parameter(torch.full((8,), initial, device=device, dtype=torch.float32))
        p.grad = torch.ones_like(p)
        return p

    # At this LR a unit gradient changes zero but rounds away at one. Only
    # group 1 changes, and only on its second device.
    changed = parameter(second, 0.0)
    optimizer = torch.optim.SGD([
        {"params": [parameter(first), parameter(second)]},
        {"params": [parameter(first), changed]},
        {"params": [parameter(first)]},
        {"params": [parameter(second)]},
    ], lr=1e-12, foreach=False)
    watch_updates(optimizer)
    with pytest.warns(RuntimeWarning, match="no sampled parameter change") as caught:
        optimizer.step()
    assert changed.ne(0).all()
    messages = [str(w.message) for w in caught if w.category is RuntimeWarning]
    assert len(messages) == 3
    for index, message in zip((0, 2, 3), messages, strict=True):
        assert message.startswith(f"Optimizer group {index} ")
