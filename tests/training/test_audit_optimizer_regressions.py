import json
import math

import pytest
import torch

from nanochat.model import optim
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.gpt_optimizer import build_adamw_optimizer, optimizer_parameter_names
from nanochat.post_training.preference import dpo_loss_from_logps
from nanochat.post_training.process_reward import audit_process_records, normalize_process_records
from scripts.checkpoint.migrate_qkv import convert_tensors, migrate_adamw_state
from tasks.sft_mixture_config import WeightedTaskMixture


def test_weighted_mixture_rejects_realizable_float_interval_without_random_tick():
    with pytest.raises(ValueError, match="unreachable source"):
        WeightedTaskMixture([[0], [1], [2]], [.25 + 2**-54, 2**-54, .75 - 2**-53])
    mixture = WeightedTaskMixture([[0], [1], [2]], [1., 2., 3.], epoch_size=64)
    assert {mixture[index] for index in range(len(mixture))} == {0, 1, 2}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_unsmoothed_dpo_large_positive_margin_keeps_zero_loss_and_gradient(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    chosen = torch.tensor([-1.], device=device, requires_grad=True)
    rejected = torch.tensor([-11.], device=device, requires_grad=True)
    reference = torch.zeros(1, device=device)
    result = dpo_loss_from_logps(chosen, rejected, reference, reference, beta=1e38)
    assert result.losses.item() == 0.0 and result.accuracy.item() == 1
    assert all(grad.item() == 0 for grad in torch.autograd.grad(result.losses.sum(), (chosen, rejected)))
    with pytest.raises(ValueError, match="finite and positive"):
        dpo_loss_from_logps(chosen, rejected, reference, reference, beta=math.inf)


def test_prm_audit_records_all_categories_and_training_remains_strict(tmp_path):
    source = tmp_path / "process.jsonl"
    row = {"prompt": "How many?", "steps": [
        {"text": "valid", "audit_label": "valid_step"},
        {"text": "wrong", "audit_label": "introduces_error"},
        {"text": "unknown", "audit_label": "unverifiable"},
        {"text": "missing"}, {"text": "invalid", "audit_label": []},
    ]}
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = audit_process_records(source)
    for key in ("verifiable", "incorrect", "unverifiable", "missing", "invalid"):
        assert report[f"{key}_steps"] == 1
    assert report["examples"] == 2 and report["status"] == "warning"
    with pytest.raises(ValueError, match="needs label or correct"):
        normalize_process_records(source)


def test_adamw_group_decay_update_and_qkv_state_migration():
    config = dict(sequence_len=8, vocab_size=64, n_layer=1, n_head=2,
                  n_kv_head=1, n_embd=32, lm_head_bias=True)
    model = GPT(GPTConfig(**config))
    model.init_weights(embedding_dtype=torch.float32)
    target = GPT(GPTConfig(**config, qkv_fusion=True))
    rates = dict(embedding=.1, lm_head=.2, norm=.3, bias=.4, matrix=.5)
    optimizer = build_adamw_optimizer(model, lr=.01, group_weight_decay=rates)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for parameter in parameters.values():
            parameter.fill_(1)
            parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    for name, kind in (("transformer.wte.weight", "embedding"), ("lm_head.weight", "lm_head"),
                       ("final_norm.weight", "norm"), ("lm_head.bias", "bias"),
                       ("transformer.h.0.attn.c_q.weight", "matrix")):
        assert parameters[name].flatten()[0].item() == pytest.approx(1 - .01 * rates[kind])
    assert len(build_adamw_optimizer(model, lr=.01).param_groups) == 1
    target.load_state_dict(convert_tensors(model.state_dict(), model.config, fused=True))
    migrated, names = migrate_adamw_state(optimizer.state_dict(), optimizer_parameter_names(model, optimizer),
                                         model.state_dict(), model.config, target, step=1)
    target_optim = build_adamw_optimizer(target, lr=.01, group_weight_decay=rates)
    assert optimizer_parameter_names(target, target_optim) == names
    target_optim.load_state_dict(migrated)
    assert {g["decay_group"]: g["weight_decay"] for g in target_optim.param_groups} == rates
    assert len(target_optim.state) == len(list(target.parameters()))
    tied = GPT(GPTConfig(**config, tie_embedding=True))
    with pytest.raises(ValueError, match="tied embedding"):
        build_adamw_optimizer(tied, lr=.01, group_weight_decay=rates)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("shape", [(4, 4), (3, 7), (7, 3)])
def test_muon_extreme_finite_gradient_matches_independent_svd(device, shape, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(optim, "COMPUTE_DTYPE", torch.float32)
    generator = torch.Generator().manual_seed(23)
    for magnitude in (1e-8, 1., 1e8, 1e20):
        values = torch.randn(*shape, generator=generator).to(device) * magnitude
        u, s, vh = torch.linalg.svd(values.double(), full_matrices=False)
        s = s / (s.norm() * 1.01 + 1e-6)
        for _ in range(5):
            s = 3.4445 * s - 4.7750 * s.pow(3) + 2.0315 * s.pow(5)
        reference = (u * s) @ vh
        grads = values.unsqueeze(0)
        parameter = torch.zeros_like(grads)
        zero, one = torch.tensor(0.), torch.tensor(1.)
        optim.muon_step_fused(grads, parameter, torch.zeros_like(grads), torch.empty(0),
                             zero, one, zero, zero, 5, -1, False, False, False, False, False)
        torch.testing.assert_close(-parameter[0].double(), reference, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_muon_equilibration_preserves_zero_row_with_huge_finite_gradients(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(optim, "COMPUTE_DTYPE", torch.bfloat16 if device == "cuda" else torch.float32)
    gradients = torch.zeros((1, 2, 64), device=device)
    gradients[:, 0, :] = 1e38
    parameters = torch.zeros_like(gradients)
    zero, one = torch.tensor(0.), torch.tensor(1.)
    optim.muon_step_fused(gradients, parameters, torch.zeros_like(gradients), torch.empty(0),
                         zero, one, zero, zero, 5, -1, False, True, False, False, False)
    assert torch.isfinite(parameters).all()
    assert not parameters[:, 1, :].any()
    assert 0.5 < parameters.float().norm().item() < 1.5


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_combined_adamw_step_keeps_representable_second_moment(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    parameter = torch.nn.Parameter(torch.zeros(2, device=device))
    reference = torch.nn.Parameter(parameter.detach().double())
    hyperparameters = dict(lr=0.1, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)
    optimizer = optim.MuonAdamW(
        [{"kind": "adamw", "params": [parameter], **hyperparameters}], compile_step=device == "cuda",
    )
    oracle = torch.optim.AdamW([reference], **hyperparameters)
    for large, ordinary in ((2e19, 1.0), (-2e19, 0.25), (1.0, -0.5)):
        parameter.grad = torch.tensor([large, ordinary], device=device)
        reference.grad = parameter.grad.double()
        optimizer.step()
        oracle.step()
        # The production kernel uses FP32 scalars for decimal betas and bias correction.
        torch.testing.assert_close(parameter.double(), reference, rtol=1e-5, atol=1e-8)
        for moment in ("exp_avg", "exp_avg_sq"):
            actual = optimizer.state[parameter][moment]
            expected = oracle.state[reference][moment]
            torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_muon_momentum_stays_finite_when_large_gradients_change_sign(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(optim, "COMPUTE_DTYPE", torch.float32)
    parameter = torch.nn.Parameter(torch.zeros((2, 2), device=device))
    optimizer = optim.MuonAdamW([{
        "kind": "muon", "params": [parameter], "momentum": 0.9, "lr": 0.1,
        "beta2": 0.95, "weight_decay": 0.0, "ns_steps": 5,
    }], compile_step=device == "cuda")
    expected_parameter = torch.zeros_like(parameter, dtype=torch.float64)
    expected_momentum = torch.zeros_like(expected_parameter)
    for value in (3e38, 3e38, -3e38):
        parameter.grad = torch.full_like(parameter, value)
        gradient = parameter.grad.double()
        expected_momentum = 0.9 * expected_momentum + 0.1 * gradient
        nesterov = 0.1 * gradient + 0.9 * expected_momentum
        # This constant 2x2 matrix has one singular value and a fixed spectrum.
        singular = nesterov.norm()
        transformed = singular / (singular * 1.01 + 1e-6)
        for _ in range(5):
            transformed = 3.4445 * transformed - 4.7750 * transformed.pow(3) + 2.0315 * transformed.pow(5)
        expected_parameter -= 0.1 * transformed * (nesterov / singular)
        optimizer.step()
        actual_momentum = optimizer.state[parameter]["momentum_buffer"][0]
        torch.testing.assert_close(actual_momentum.double(), expected_momentum, rtol=2e-6, atol=0)
        torch.testing.assert_close(parameter.double(), expected_parameter, rtol=2e-4, atol=2e-5)
