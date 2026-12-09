from argparse import Namespace

import pytest
import torch

from nanochat.model.flash_attention import attention_backend
from scripts.base import adamw_equivalence as audit


@pytest.mark.parametrize("weight_decay,amsgrad,maximize", [(0.0, False, False), (0.03, True, True)])
def test_adamw_multistep_fp64_reference(weight_decay, amsgrad, maximize):
    model = torch.nn.Linear(3, 1, bias=False, dtype=torch.float32)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.17, -0.31, 0.002]]))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
        weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize, foreach=False,
    )
    oracle = audit.AdamWReference(optimizer)
    checked = set()
    for step in range(1, 21):
        previous = {"weight": model.weight.detach().clone()}
        model.weight.grad = torch.tensor([[(-1)**step * 7.39e-11, 4.76e-9, 1 / step]])
        optimizer.step()
        result = oracle.check(model, optimizer, previous, step)
        if result is not None:
            checked.add(step)
            assert result["step_counters_match"]
            assert result["update"]["passed"]
            assert result["optimizer_state"]["passed"]
    assert checked == {1, 2, 5, 10, 20}


@pytest.fixture
def tiny_experiment():
    return Namespace(
        width=16, layers=1, head_dim=4, gqa_group_size=2, sequence_length=8, vocab_size=32,
        local_window=2, seed=3090, loss_chunk_size=2, batch_size=1, accumulation=2,
        grad_clip_norm=0.0, fused_adamw=False, chunked_impl="chunked_global",
    )


def test_qkv_parameter_and_adamw_states_match_with_identical_gradients(tiny_experiment):
    models = []
    optimizers = []
    for fused in (False, True):
        model, optimizer, _ = audit.new_experiment(
            tiny_experiment, torch.device("cpu"), torch.float32, fused_projection=fused,
        )
        models.append(model)
        optimizers.append(optimizer)

    separate, fused = models
    reference_weights = audit.canonical_qkv_tensors(separate, dict(separate.named_parameters()))
    torch.testing.assert_close(
        audit.canonical_qkv_tensors(fused, dict(fused.named_parameters())),
        reference_weights, atol=0, rtol=0,
    )
    generator = torch.Generator().manual_seed(174)
    gradients = {name: torch.randn(weight.shape, generator=generator)
                 for name, weight in reference_weights.items()}
    snapshots = []
    for model, optimizer in zip(models, optimizers, strict=True):
        previous = {key: value.detach().clone() for key, value in model.named_parameters()}
        for key, parameter in model.named_parameters():
            if key.endswith(".c_qkv.weight"):
                parameter.grad = torch.cat([
                    gradients[key.replace("c_qkv", part)] for part in ("c_q", "c_k", "c_v")
                ])
            else:
                parameter.grad = gradients[key].clone()
        optimizer.step()
        snapshots.append(audit.snapshot(model, optimizer, previous))
    for key in ("weight", "gradient", "delta", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(snapshots[0][key], snapshots[1][key], atol=0, rtol=0)
    assert snapshots[0]["step_counters"] == snapshots[1]["step_counters"] == [1]


@pytest.mark.parametrize(
    "loss_impl,fused_projection",
    [("chunked_global", False), ("full", True), ("chunked_global", True)],
    ids=["chunked", "qkv-fusion", "combined"],
)
def test_training_update_audits_loss_gradient_deltas_and_adamw_state(
    tiny_experiment, loss_impl, fused_projection,
):
    update = (
        (torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), torch.tensor([[2, -1, 4, 5, 6, 7, 8, 9]]), None),
        (torch.tensor([[4, 3, 2, 1, 5, 6, 1, 3]]), torch.tensor([[3, 2, 1, 5, 6, -1, -1, 6]]), None),
    )
    args = tiny_experiment, torch.device("cpu"), torch.float32, [update], [update]
    with attention_backend("sdpa"):
        baseline, reference = audit.run_experiment(*args, loss_impl="full", fused_projection=False)
        result, _ = audit.run_experiment(
            *args, loss_impl=loss_impl, fused_projection=fused_projection, reference=reference,
        )
    assert result["initial_sha256"] == baseline["initial_sha256"]
    assert result["first_update_sha256"] == baseline["first_update_sha256"]
    assert result["optimizer_config_sha256"] == baseline["optimizer_config_sha256"]
    step = result["trajectory_checkpoints"]["1"]
    assert step["loss_passed"] and step["gradient"]["passed"] and step["step_counters_match"]
    independent = result["optimizer_reference"]["1"]
    assert independent["update"]["passed"] and independent["optimizer_state"]["passed"]
    buckets = result["first_update_sensitivity"]["buckets_by_reference_abs_gradient_over_eps"]
    assert sum(row["count"] for row in buckets.values()) == sum(
        value.numel() for value in reference["snapshots"][1]["gradient"].values()
    )
    # The raw cross-variant delta is independently reported and retains the
    # production gate, even when both optimizers match their own inputs.
    assert (step["delta"]["atol"], step["delta"]["rtol"]) == (2e-7, 2e-5)
