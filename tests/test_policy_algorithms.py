"""Numerical references and native RLVR interruption/resume cases."""
from itertools import repeat
import json
import sys

import pytest
import torch

from nanochat.training_routes.actor_critic import value_loss
from nanochat.training_routes.advantages import terminal_gae
from nanochat.training_routes.policy import clipped, overlong_penalty


def test_gspo_clips_once_after_mean_log_ratio():
    logps = torch.tensor([-2., -4.], requires_grad=True)
    old = torch.tensor([-3., -3.])
    loss = clipped(logps, old, 2., .2, .28, sequence=True)
    torch.testing.assert_close(loss, torch.tensor(-2.))
    loss.backward()
    torch.testing.assert_close(logps.grad, torch.tensor([-1., -1.]))
    for sign, expected in ((1., -1.28), (-1., .8)):
        loss = clipped(old + sign, old, sign, .2, .28, sequence=True)
        torch.testing.assert_close(loss, torch.tensor(expected))
    assert not torch.isfinite(clipped(old + torch.inf, old, 1., .2, .28, sequence=True))


@pytest.mark.parametrize("length,want", [(1, 0.), (6, 0.), (7, .25), (8, .5), (9, .5)])
def test_dapo_soft_limit_excludes_observations(length, want):
    labels = [-100] * 9 + [7] * 5 + [-100] * 12 + [1] * length
    assert overlong_penalty(labels, 8, 2, .5) == want


def test_ppo_gae_detached_targets_and_clipped_value_fit():
    values = torch.tensor([.1, .2, .5], requires_grad=True)
    adv, targets = terminal_gae(values, 1., .9, .6)
    last = .5
    middle = .9 * .5 - .2 + .54 * last
    first = .9 * .2 - .1 + .54 * middle
    torch.testing.assert_close(adv, torch.tensor([first, middle, last]))
    torch.testing.assert_close(targets, adv + values)
    assert not adv.requires_grad and not targets.requires_grad
    assert terminal_gae(values[:1], 0., .9, .6)[0].item() == pytest.approx(-.1)
    with pytest.raises(ValueError):
        terminal_gae(values[:0], 1., 1., .95)
    pred = torch.tensor([.7, .1], requires_grad=True)
    loss = value_loss(pred, torch.zeros(2), torch.ones(2), .2)
    torch.testing.assert_close(loss, torch.tensor([.32, .405]))
    loss.sum().backward()
    torch.testing.assert_close(pred.grad, torch.tensor([0., -.9]))


@pytest.mark.parametrize("active_only", [False, True])
@pytest.mark.parametrize("algorithm,group_size", [("ppo", 1), ("ppo", 2), ("gspo", 2), ("dapo", 2)])
def test_rlvr_native_update_and_resume(tmp_path, monkeypatch, algorithm, group_size, active_only):
    from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint, save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from scripts.stage_train import main
    from test_checkpoint_manager import make_tokenizer, small_config

    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    config.sequence_len = 128
    initial = GPT(config)
    initial.init_weights()
    source, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(source, 0, initial.state_dict(), None, bind_model_config(config), tokenizer=tok)
    for split in ("train", "validation"):
        (tmp_path / split).write_text(json.dumps(dict(prompt=split, answer="2")))
    argv = ["rlvr", "--source-dir", str(source), "--source-step=0", "--output-dir", str(out),
            "--train", str(tmp_path / "train"), "--validation", str(tmp_path / "validation"),
            "--steps=2", "--device=cpu", "--reply-budget=8", "--advantage", algorithm,
            "--group-size", str(group_size), f"--min-active-trajectories={group_size * 2}"]
    if algorithm == "dapo":
        argv += ["--overlong-buffer=3"]
    if active_only:
        argv += ["--rlvr-active-only"]
    replies = iter(["2"] * (group_size * 2) if algorithm == "ppo" else ["2", "3"] * 2)

    def generate(self, prefix, budget, *, temperature, seed):
        text = next(replies) if temperature else "2"
        return iter(tok.encode(text) + [tok.encode_special("<|assistant_end|>")])

    class StopAfterUpdate:
        polls = iter([False, True])
        requested = property(lambda self: next(self.polls))

        def install(self):
            pass

        def restore(self):
            pass

    monkeypatch.setattr(GPT, "generate", generate)
    monkeypatch.setattr(sys, "argv", argv)
    with monkeypatch.context() as stop:
        stop.setattr("scripts.stage_train.StopSignals", StopAfterUpdate)
        with pytest.raises(SystemExit) as interrupted:
            main("rlvr")
        assert interrupted.value.code == 130
    cpu = torch.device("cpu")
    first = load_optimizer_checkpoint(out, 1, cpu, rank=0)
    monkeypatch.setattr(sys, "argv", argv + ["--resume-step=1"])
    main("rlvr")
    last = load_optimizer_checkpoint(out, 2, cpu, rank=0)
    trained, _, meta = build_model(out, 2, cpu, "eval")
    assert any(not torch.equal(x, y) for x, y in zip(initial.parameters(), trained.parameters(), strict=True))
    assert meta["stage_training"]["budget"]["successful_updates"] == 4
    assert meta["stage_training"]["settings"].get("rlvr_active_only", False) is active_only
    if algorithm == "ppo":
        assert first["rlvr_critic"]["weight"].count_nonzero()
        assert not torch.equal(first["rlvr_critic"]["weight"], last["rlvr_critic"]["weight"])
        assert all(int(last["state"][i]["step"]) == 4 for i in last["param_groups"][0]["params"][-2:])
        assert all("critic" not in key for key in trained.state_dict())
        rejected = tmp_path / "rejected"
        invalid_args = list(argv)
        invalid_args[invalid_args.index("--output-dir") + 1] = str(rejected)
        replies = repeat("3")
        monkeypatch.setattr(sys, "argv", invalid_args)
        with pytest.raises(ValueError, match="No reward variation"):
            main("rlvr")
        assert not list(rejected.glob("model_*.pt"))
