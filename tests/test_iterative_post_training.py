"""Regression cases for generated datasets, promotion boundaries and preference losses."""
import json

import pytest
import torch

from nanochat.training_routes.mining import isolate, mining_options, read_split, select
from nanochat.training_routes.preference import kto_feedback, preference_loss
from scripts.training_cycle import validate


def test_miner_keeps_context_and_excludes_uncertain_or_unterminated_negatives():
    history = [dict(role="user", content="红蓝两把伞。"), dict(role="assistant", content="要哪把？"),
               dict(role="user", content="第二把是什么颜色？")]
    row = dict(prompt=history, verifier="judge", domain="多轮", rubric="保持指代", chosen="蓝色")
    cfg = mining_options({})
    data, counts = select([row], [(None, {"蓝色": .99, "不确定": .5})], cfg)
    assert counts["failures"] == {"多轮": 1}
    assert data["dpo"] == []
    item, = data["distill"]
    assert item["messages"][:-1] == history and item["supervise_final_only"]
    assert "rubric" not in item and "chosen" not in item
    data, _ = select([row], [("红色", {"蓝色": .95, "红色": .02})], cfg)
    pair, = data["dpo"]
    assert pair["chosen"] == "蓝色" and pair["rejected"] == "红色"
    assert pair["prompt"] == history


def test_prompt_leak_in_old_turn_and_changed_snapshot(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(dict(prompt="初始问题", answer="答")), encoding="utf8")
    rows, digest = read_split(path, "train")
    history = [dict(role="user", content="初始问题"), dict(role="assistant", content="答"),
               dict(role="user", content="继续")]
    with pytest.raises(ValueError, match="leakage"):
        isolate(rows, [dict(prompt=history)])
    path.write_text(json.dumps(dict(prompt="新问题", answer="答")), encoding="utf8")
    with pytest.raises(ValueError, match="changed"):
        read_split(path, "train", expected=digest)


def test_loop_is_explicit_and_preserves_legacy_order():
    stages = [dict(mode="tokenizer"), dict(mode="base", steps=1), dict(mode="sft", steps=1)]
    block = [dict(mode=mode, steps=1) for mode in ("rlvr", "sft", "dpo")]
    plan = dict(stages=stages, evaluations=[dict(min_accuracy=.1, max_drop=.01)])
    with pytest.raises(ValueError):
        validate(dict(plan, stages=stages + block))
    assert validate(dict(plan, post_training_loop=dict(rounds=2, stages=block))) == stages + block * 2
    for count in (False, 0, -1):
        with pytest.raises(ValueError):
            validate(dict(plan, post_training_loop=dict(rounds=count, stages=block)))


def test_kto_boolean_feedback_masks_prompt_and_reverses_gradient():
    policy = torch.tensor([[[float("nan"), 0.], [.4, -.2]]], requires_grad=True)
    labels = torch.tensor([[-100, 0]])
    reference = torch.zeros_like(policy)
    for sign in (True, False):
        loss, _ = kto_feedback(policy, reference, labels, sign, .2)
        grad, = torch.autograd.grad(loss, policy)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
        assert not grad[0, 0].any()
        assert (grad[0, 1, 0] < 0).item() == sign


def test_orpo_chosen_nll_and_odds():
    policy = torch.tensor([-2., -6.], requires_grad=True)
    loss, gap = preference_loss("orpo", policy, None, .2, torch.tensor([2., 3.]), 0.)
    p = torch.tensor([-1., -2.]).exp()
    expected = torch.logit(p)
    torch.testing.assert_close(gap, expected[0] - expected[1])
    torch.testing.assert_close(loss, 1. - .2 * gap.sigmoid().log())
    loss.backward()
    assert policy.grad[0] < 0 < policy.grad[1]
