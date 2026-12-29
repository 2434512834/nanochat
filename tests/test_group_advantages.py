"""Repeated imperfect rewards cannot be used as a learning signal."""

import json
from random import Random
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.advantages import group_advantages
from nanochat.training_routes.encoding import encode_row
from scripts.rlvr_train import rollout
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("method", ["center", "rloo", "grpo"])
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float32, torch.float64]
)
def test_equal_nonzero_rewards_have_exact_zero_signal(method, dtype):
    for size, reward in [(7, 0.1), (8, 0.15), (9, -0.15), (8, torch.finfo(dtype).max)]:
        rewards = torch.full((size,), reward, dtype=dtype)
        values = group_advantages(rewards, method)
        assert values.dtype == dtype and values.shape == rewards.shape
        assert torch.equal(values, torch.zeros_like(rewards))


@pytest.mark.parametrize("method", ["center", "rloo", "grpo"])
def test_unequal_groups_keep_original_loss_and_gradient(method):
    for source in (
        [0.2, -0.9, 0.1, 0.3, 0.0, 0.1, 1.0],
        [0.0, 1.0e-8],
        [0.1, 0.2, 0.3, 0.4],
    ):
        rewards = torch.tensor(source).repeat_interleave(2)[::2]
        assert not rewards.is_contiguous()
        rewards.requires_grad_()
        expected = rewards - rewards.mean()
        if method == "grpo":
            expected = expected / rewards.std(unbiased=False).clamp_min(1e-6)
        if method == "rloo":
            expected = expected * (len(rewards) / (len(rewards) - 1))
        actual = group_advantages(rewards, method)
        assert torch.equal(actual, expected) and torch.count_nonzero(actual) > 0
        coeff = torch.arange(len(rewards), dtype=torch.float32)
        a, b = (
            torch.autograd.grad((t * coeff).sum(), rewards)[0]
            for t in (actual, expected)
        )
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("method", ["center", "rloo", "grpo"])
def test_nonfinite_group_is_not_converted_to_zero(method):
    for v in [float("nan"), float("inf"), -float("inf")]:
        assert not torch.isfinite(group_advantages(torch.full((8,), v), method)).all()
        assert not torch.isfinite(
            group_advantages(torch.tensor([0.2, v]), method)
        ).all()


def test_invalid_group_or_method_and_singleton():
    for mode in ("center", "grpo"):
        assert group_advantages(torch.tensor([0.1]), mode).item() == 0.0
        with pytest.raises(ValueError):
            group_advantages(torch.empty(0), mode)
    with pytest.raises(ValueError):
        group_advantages(torch.tensor([0.1]), "rloo")
    with pytest.raises(ValueError):
        group_advantages(torch.ones(2), "invalid")


@pytest.mark.parametrize("reply", ["乙", "未知"])
@pytest.mark.parametrize("size,bonus", [(7, 0.4), (8, 0.6)])
def test_wrong_or_false_refusal_cannot_activate_online_reward(reply, size, bonus):
    tok = make_tokenizer()
    example = next(
        encode_row({"prompt": "谁是记录员？", "response": "甲"}, "rlvr", tok, 192)
    )
    stop = tok.encode_special("<|assistant_end|>")

    def generate(*args, **kwargs):
        return iter(tok.encode(reply) + [stop])

    args = SimpleNamespace(
        advantage="grpo", group_size=size, reply_budget=16, verifier="exact"
    )
    sampled, hits = rollout(
        SimpleNamespace(generate=generate),
        tok,
        example,
        Random(13),
        192,
        args,
        lambda *_: bonus,
    )
    assert len(sampled) == size and hits == 0
    assert [adv for _, adv in sampled] == [0.0] * size


@pytest.mark.parametrize("method", ["grpo", "center", "rloo"])
def test_stage_rejects_flat_reward_before_optimizer_or_publication(
    tmp_path, monkeypatch, method
):
    from scripts.stage_train import main

    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    config.sequence_len = 192
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        model = GPT(config)
        model.init_weights()
    source = tmp_path / "parent"
    output = tmp_path / "rlvr"
    save_checkpoint(
        source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok
    )
    _, _, meta = build_model(source, 0, torch.device("cpu"), "eval")
    head = tmp_path / "head.pt"
    torch.save(
        dict(
            kind="outcome",
            prompts=[],
            weight=torch.zeros(config.n_embd),
            bias=0.4054652,
            source=meta["checkpoint_id"],
        ),
        head,
    )
    args = [
        "rlvr",
        "--source-dir",
        str(source),
        "--source-step",
        "0",
        "--steps",
        "1",
        "--device",
        "cpu",
        "--output-dir",
        str(output),
        "--group-size",
        "8",
        "--online-reward",
        str(head),
        "--verifier",
        "numeric_last",
        "--advantage",
        method,
    ]
    for key, prompt in [("train", "一加一"), ("validation", "二乘一")]:
        path = tmp_path / key
        path.write_text(
            json.dumps(dict(prompt=prompt, response="2", teacher="rule")),
            encoding="utf-8",
        )
        args.extend(["--" + key, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    stop = tok.encode_special("<|assistant_end|>")
    monkeypatch.setattr(
        GPT, "generate", lambda *a, **kw: iter(tok.encode("3") + [stop])
    )
    def forbidden_step(*args, **kwargs):
        pytest.fail("AdamW must not advance moments or apply decay for a flat reward group")

    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden_step)
    with pytest.raises(ValueError, match="No reward variation"):
        main("rlvr")
    assert not list(output.rglob("*.pt"))


@pytest.mark.parametrize("method", ["center", "rloo", "grpo"])
@pytest.mark.parametrize("sign", [1, -1])
def test_adjacent_rewards_keep_both_signals(method, sign):
    rewards = sign * torch.tensor([1., 1. - 2**-24])
    for pair in (rewards, rewards.flip(0)):
        reference = pair.double() - pair.double().mean()
        if method == "rloo":
            reference *= 2
        elif method == "grpo":
            reference /= 1e-6
        actual = group_advantages(pair, method)
        assert torch.equal(actual, reference.float())
        assert actual.sum() == 0 and actual[pair.argmax()] > 0


def test_verifier_flat_groups_ignore_auxiliary_score_differences(monkeypatch):
    from types import SimpleNamespace
    from nanochat.training_routes.advantages import verifiable_group_signal
    from scripts import rlvr_train

    raw = torch.zeros(4)
    shaped = torch.tensor([0., .05, .1, .2])
    chosen, flat = verifiable_group_signal(raw, shaped)
    assert flat and torch.equal(chosen, raw)
    assert not group_advantages(chosen, "grpo").any()
    mixed, flat = verifiable_group_signal(torch.tensor([0., 0., 1., 1.]), shaped)
    assert not flat and torch.equal(mixed, shaped)
    torch.testing.assert_close(group_advantages(torch.tensor([0., 0., 1., 1.]), "grpo"),
                               torch.tensor([-1., -1., 1., 1.]))

    samples = [(([1], [1]), value, 0.) for value in shaped.tolist()]
    monkeypatch.setattr(rlvr_train, "sample_group", lambda *a, **kw: samples)
    group, hits = rlvr_train.rollout(None, None, None, None, 8,
                                     SimpleNamespace(advantage="grpo"), scorer=lambda *a: 0.)
    assert hits == 0 and all(advantage == 0 for _, advantage in group)
