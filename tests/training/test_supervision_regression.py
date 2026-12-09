import math
from types import SimpleNamespace

import pytest
import torch

import chat.engine as engine_module
from chat.engine import Engine
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.post_training.preference import dpo_loss_from_logps
from nanochat.post_training.reward_model import reward_pair_loss
from nanochat.post_training.rl_objective import scale_gradients_for_token_mean
from scripts.preference.chat_rm import reward_checkpoint_is_better, save_reward_checkpoint
from scripts.sft import chat_sft
from tasks.prm.prm_eval import process_reward_metrics


@pytest.mark.parametrize(("gap", "margin"), [(2.0, 0.0), (0.0, 0.0), (-2.0, 0.5)])
def test_reward_pair_loss_and_gradient_allow_any_input_order(gap, margin):
    rewards = torch.nn.Parameter(torch.tensor([gap, 0.0], dtype=torch.float64))
    batch = SimpleNamespace(
        chosen_inputs=torch.tensor([0]),
        rejected_inputs=torch.tensor([1]),
        chosen_targets=None,
        rejected_targets=None,
    )
    result = reward_pair_loss(lambda indices, _: rewards[indices], batch, margin=margin)
    assert result.loss.item() == pytest.approx(math.log1p(math.exp(margin - gap)))
    assert result.accuracy.item() == int(gap > margin)
    result.loss.backward()
    assert rewards.grad[0] < 0 < rewards.grad[1]
    torch.optim.SGD([rewards], lr=0.1).step()
    assert (rewards[0] - rewards[1]).item() > gap


def test_rm_validation_ties_and_independent_best_file(tmp_path):
    assert reward_checkpoint_is_better(0.4, 0.4, best_val_loss=0.5, best_accuracy=0.8)
    assert reward_checkpoint_is_better(0.5, 0.9, best_val_loss=0.5, best_accuracy=0.8)
    assert not reward_checkpoint_is_better(0.5, 0.8, best_val_loss=0.5, best_accuracy=0.8)
    assert not reward_checkpoint_is_better(0.6, 1.0, best_val_loss=0.5, best_accuracy=0.8)

    model = SimpleNamespace(gpt=make_model(), reward_head=torch.nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.reward_head.parameters())
    meta = {"tokenizer_fingerprint": "sha256:" + "a" * 64}
    best = tmp_path / "reward_best.pt"
    latest = tmp_path / "reward.pt"
    options = dict(
        meta=meta,
        metrics={"val": {"loss": 0.5}},
        config={},
        training_contract={},
        training_state={},
    )
    save_reward_checkpoint(str(best), model, optimizer, step=2, **options)
    with torch.no_grad():
        model.reward_head.weight.add_(1)
    save_reward_checkpoint(str(latest), model, optimizer, step=3, **options)
    assert torch.load(best, weights_only=True)["step"] == 2
    assert torch.load(latest, weights_only=True)["step"] == 3
    assert not torch.equal(
        torch.load(best, weights_only=True)["reward_head_state_dict"]["weight"],
        torch.load(latest, weights_only=True)["reward_head_state_dict"]["weight"],
    )


def test_prm_calibration_and_average_precision_against_hand_calculation():
    result = process_reward_metrics([0.9, 0.6, 0.6, 0.1], [1, 0, 1, 0], bins=2)
    assert result["steps"] == 4
    assert result["calibration"]["brier_score"] == pytest.approx((0.01 + 0.36 + 0.16 + 0.01) / 4)
    assert result["calibration"]["ece"] == pytest.approx((0.1 + 0.1) / 4)
    assert result["ranking"]["average_precision"] == pytest.approx(0.5 + 0.5 * (2 / 3))
    assert result["ranking"]["precision"] == pytest.approx(2 / 3)
    assert result["ranking"]["recall"] == 1


@pytest.mark.parametrize(
    ("probabilities", "labels", "precision", "recall"),
    [([], [], None, None), ([1, 0], [1, 1], 1, 0.5), ([1, 0], [0, 0], 0, None)],
)
def test_prm_degenerate_ranking_reports_unavailable_metrics(
    probabilities, labels, precision, recall
):
    result = process_reward_metrics(probabilities, labels)
    assert result["ranking"]["average_precision"] is None
    assert result["ranking"]["precision"] == precision
    assert result["ranking"]["recall"] == recall
    assert (result["calibration"]["brier_score"] is None) == (not probabilities)


def test_sft_zero_local_supervision_and_global_window_validation(monkeypatch):
    remote = iter([torch.tensor(12.0), torch.tensor(3)])

    def reduce_sum(value, op):
        assert op == chat_sft.dist.ReduceOp.SUM
        value.add_(next(remote))

    monkeypatch.setattr(chat_sft.dist, "all_reduce", reduce_sum)
    loss, samples, count = chat_sft.reduce_sft_supervised_loss(
        torch.tensor(0.0), torch.tensor(0), distributed=True
    )
    assert (loss.item(), samples.item(), count) == (4, 3, 3)
    parameter = torch.nn.Parameter(torch.ones(1))
    parameter.grad = torch.tensor([6.0])
    scale_gradients_for_token_mean([parameter], samples, world_size=2)
    assert parameter.grad.item() == 4
    with pytest.raises(RuntimeError, match="no supervised assistant tokens"):
        chat_sft.reduce_sft_supervised_loss(torch.tensor(0.0), torch.tensor(0), distributed=False)


def test_sft_loss_is_global_token_mean_across_an_empty_microbatch():
    model = make_model()
    ids = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
    targets = torch.tensor([[-1, -1, -1, -1], [-1, 6, 7, 8]])
    parts = [
        model(x[None], y[None], loss_reduction="sum") for x, y in zip(ids, targets, strict=True)
    ]
    assert parts[0].item() == 0.0
    loss, _, count = chat_sft.reduce_sft_supervised_loss(
        sum(parts), (targets != -1).sum(), distributed=False
    )
    assert count == 3
    logits = model(ids)
    expected = -torch.log_softmax(logits, dim=-1)[1, 1:][torch.arange(3), targets[1, 1:]].mean()
    torch.testing.assert_close(loss, expected)


def test_sft_fp16_backward_prescale_avoids_overflow_then_preserves_token_mean():
    parameter = torch.nn.Parameter(torch.ones(16))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    unscaled_sum = parameter.half().float().sum()
    torch.amp.GradScaler("cpu").scale(unscaled_sum).backward()
    assert not torch.isfinite(parameter.grad).all()
    optimizer.zero_grad(set_to_none=True)

    scaler = torch.amp.GradScaler("cpu")
    divisor = 16
    loss_sum = parameter.half().float().sum()
    scaler.scale(loss_sum / divisor).backward()
    scaler.unscale_(optimizer)
    scale_gradients_for_token_mean([parameter], 16, local_loss_divisor=divisor)
    torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 1 / 16))
    scaler.step(optimizer)
    torch.testing.assert_close(parameter, torch.full_like(parameter, 1 - 0.1 / 16))


@pytest.mark.parametrize("micro_rows,available_rows", [(4, 4), (2, 4), (1, 4), (2, 3), (1, 3)])
def test_sft_update_matches_full_batch_with_unequal_and_partial_microbatches(
    micro_rows, available_rows,
):
    inputs = torch.arange(16).reshape(4, 4)[:available_rows]
    targets = torch.tensor([[2, 3, 4, 5], [-1, -1, -1, -1], [-1, -1, 8, 9], [-1, 1, -1, -1]])
    targets = targets[:available_rows]
    reference = make_model()
    candidate = make_model()
    reference.compute_dtype = candidate.compute_dtype = torch.float32
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.001)
    actual_optimizer = torch.optim.AdamW(candidate.parameters(), lr=0.001)
    expected_loss = reference(inputs, targets)
    expected_loss.backward()
    loss_sum = torch.zeros(())
    count = torch.zeros((), dtype=torch.long)
    for x, y in zip(inputs.split(micro_rows), targets.split(micro_rows), strict=True):
        part = candidate(x, y, loss_reduction="sum")
        loss_sum += part.detach()
        count += (y != -1).sum()
        part.backward()
    loss, denominator, _ = chat_sft.reduce_sft_supervised_loss(loss_sum, count, distributed=False)
    scale_gradients_for_token_mean(candidate.parameters(), denominator)

    torch.testing.assert_close(loss, expected_loss)
    for actual, expected in zip(candidate.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
    expected_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.2)
    actual_norm = torch.nn.utils.clip_grad_norm_(candidate.parameters(), 0.2)
    torch.testing.assert_close(actual_norm, expected_norm, atol=1e-6, rtol=1e-5)
    expected_optimizer.step()
    actual_optimizer.step()
    torch.testing.assert_close(candidate.state_dict(), reference.state_dict(), atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(
        actual_optimizer.state_dict()["state"], expected_optimizer.state_dict()["state"],
        atol=1e-7, rtol=1e-5,
    )


class SamplerTokenizer:
    def get_stop_token_ids(self):
        return set()


def make_model():
    torch.manual_seed(29)
    model = GPT(
        GPTConfig(sequence_len=16, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=16)
    )
    model.init_weights()
    return model


def test_rl_training_logprob_matches_real_on_policy_sampling_including_stop(monkeypatch):
    model = make_model().eval()
    engine = Engine(model, SamplerTokenizer())
    captured = []
    original = engine_module.sample_next_token

    def observe(logits, rng, **kwargs):
        sampled = original(logits, rng, **kwargs)
        assert kwargs["temperature"] == 1.0 and kwargs["top_k"] == 0
        captured.append(torch.log_softmax(logits.float(), dim=-1).gather(-1, sampled).item())
        return sampled

    monkeypatch.setattr(engine_module, "sample_next_token", observe)
    prompt = [2, 3, 4]
    options = dict(max_tokens=4, temperature=1.0, top_k=0, seed=9)
    probe, _ = engine.generate_batch(prompt, **options)
    terminal = probe[0][-1]
    captured.clear()
    sequences, masks = engine.generate_batch(
        prompt, include_terminal_tokens=True, stop_token_ids=[terminal], **options
    )
    assert sequences[0][-1] == terminal and masks[0][-1] == 1
    inputs = torch.tensor([sequences[0][:-1]])
    labels = torch.tensor([sequences[0][1:]])
    valid = torch.tensor([masks[0][1:]], dtype=torch.bool)
    labels[~valid] = -1
    result = -model(inputs, labels, loss_reduction="none").view_as(inputs)
    torch.testing.assert_close(result[valid], torch.tensor(captured), rtol=1e-5, atol=1e-6)


def test_prm_soft_labels_are_preserved_in_calibration():
    result = process_reward_metrics([0.8, 0.3], [0.75, 0.25], bins=2)
    assert result["calibration"]["brier_score"] == pytest.approx(0.0025)
    assert result["calibration"]["ece"] == pytest.approx(0.05)
    assert result["ranking"]["average_precision"] == 1.0


@pytest.mark.parametrize("smoothing", [0.0, 0.2])
def test_dpo_logratio_label_smoothing_and_gradients(smoothing):
    chosen = torch.tensor([-2.0], dtype=torch.float64, requires_grad=True)
    rejected = torch.tensor([-4.0], dtype=torch.float64, requires_grad=True)
    output = dpo_loss_from_logps(
        chosen,
        rejected,
        torch.tensor([-3.0]),
        torch.tensor([-4.0]),
        beta=0.5,
        label_smoothing=smoothing,
    )
    expected = (1 - smoothing) * math.log1p(math.exp(-0.5)) + smoothing * math.log1p(math.exp(0.5))
    assert output.losses.item() == pytest.approx(expected)
    output.losses.sum().backward()
    expected_grad = 0.5 * (1 / (1 + math.exp(-0.5)) - (1 - smoothing))
    assert chosen.grad.item() == pytest.approx(expected_grad)
    assert rejected.grad.item() == pytest.approx(-expected_grad)


def test_rm_restores_backbone_reward_head_and_optimizer_before_next_update(tmp_path):
    from nanochat.post_training.reward_model import (
        RewardModel,
        load_reward_checkpoint_payload_cpu,
        restore_reward_training_checkpoint_states,
    )

    gold = RewardModel(make_model())
    optimizer = torch.optim.AdamW(gold.parameters(), lr=0.003, foreach=False)
    batch = SimpleNamespace(
        chosen_inputs=torch.tensor([[1, 2, 3]]),
        rejected_inputs=torch.tensor([[1, 4, 5]]),
        chosen_targets=torch.tensor([[-1, 3, 4]]),
        rejected_targets=torch.tensor([[-1, 5, 6]]),
    )

    def update(model, opt):
        loss = reward_pair_loss(model, batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach()

    update(gold, optimizer)
    path = tmp_path / "reward.pt"
    save_reward_checkpoint(
        str(path),
        gold,
        optimizer,
        meta={"tokenizer_fingerprint": "sha256:" + "a" * 64},
        step=1,
        metrics={},
        config={},
        training_contract={},
        training_state={"cursor": 1},
    )
    expected = update(gold, optimizer)
    resumed = RewardModel(make_model())
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.003, foreach=False)
    payload = load_reward_checkpoint_payload_cpu(path)
    assert payload["training_state"] == {"cursor": 1}
    restore_reward_training_checkpoint_states(resumed, resumed_optimizer, payload)
    torch.testing.assert_close(update(resumed, resumed_optimizer), expected, rtol=0, atol=0)
    torch.testing.assert_close(resumed.state_dict(), gold.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        resumed_optimizer.state_dict()["state"], optimizer.state_dict()["state"], rtol=0, atol=0
    )
