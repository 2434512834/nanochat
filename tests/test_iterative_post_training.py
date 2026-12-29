"""Regression cases for generated datasets, promotion boundaries and preference losses."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.training_routes.mining import isolate, mining_options, read_split, select
from nanochat.training_routes.preference import encode_feedback_validation, kto_feedback, preference_loss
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
        loss, margin = kto_feedback(policy, reference, labels, sign, .2)
        p = policy[0, 1].double().log_softmax(0)
        q = reference[0, 1].double().log_softmax(0)
        relative = p - q
        expected = .2 * (relative[0] - (p.exp() * relative).sum().detach())
        expected = expected if sign else -expected
        torch.testing.assert_close(margin.double(), expected.detach(), atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(loss.double(), (-expected).sigmoid(), atol=1e-7, rtol=1e-6)
        grad, = torch.autograd.grad(loss, policy)
        oracle, = torch.autograd.grad((-expected).sigmoid(), policy)
        torch.testing.assert_close(grad, oracle, atol=1e-7, rtol=1e-6)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
        assert not grad[0, 0].any()
        assert (grad[0, 1, 0] < 0).item() == sign


def test_kto_validation_scores_each_feedback_label(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import build_model, save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from scripts.stage_train import main
    from test_checkpoint_manager import make_tokenizer, small_config

    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len, config.compute_dtype = 128, "float32"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GPT(config)
        model.init_weights()
    source, output = tmp_path / "source", tmp_path / "trial"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    train, validation = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    train.write_text(json.dumps(dict(prompt="train", response="yes", desirable=True)) + "\n")
    validation_rows = [dict(prompt="dev pair", chosen="yes", rejected="no"),
                       dict(prompt="dev unary", response="no", desirable=False)]
    validation.write_text("\n".join(map(json.dumps, validation_rows)) + "\n")
    accepted, declined = list(encode_feedback_validation(validation_rows[0], tok, 128))
    assert [ex.info["desirable"] for ex in (accepted, declined)] == [True, False]
    for example, completion in ((accepted, "yes"), (declined, "no")):
        labels = [token for token in example[0][1] if token != -100]
        assert labels == tok.encode(completion) + [tok.encode_special("<|assistant_end|>")]
    argv = ["dpo", "--source-dir", str(source), "--source-step=0", "--output-dir", str(output),
            "--train", str(train), "--validation", str(validation), "--steps=1", "--device=cpu",
            "--preference=kto", "--example-storage=disk", "--skip-prompt-logits"]
    monkeypatch.setattr(sys, "argv", argv)
    main("dpo")
    trained, _, meta = build_model(output, 1, torch.device("cpu"), "eval")
    assert any(not torch.equal(a, b) for a, b in zip(model.parameters(), trained.parameters(), strict=True))
    training = meta["stage_training"]
    assert training["objective"] == "kto"
    assert training["settings"]["preference_validation_version"] == 2
    for timing in ("before", "after"):
        metrics = training[timing]["validation"]
        assert metrics["preference_count"] == 3
        assert metrics["kto_desirable_count"] == 1
        assert metrics["kto_undesirable_count"] == 2
    assert training["before"]["validation"]["preference_tie_rate"] == 1.


def test_kto_signed_margin_and_promotion_does_not_hide_bad_label():
    from eval.promotion import GateRejected, enforce_gates, preference_gates
    from eval.stage_metrics import evaluate_stage
    from nanochat.training_routes.agent_examples import StageExample

    def evaluate(undesirable_token):
        model = torch.nn.Linear(2, 2)
        policy, reference = torch.tensor([[2., -2.]]), torch.zeros(1, 2)
        validation = [StageExample([([0], [label])], {"desirable": desirable})
                      for desirable, label, count in ((True, 0, 6), (False, undesirable_token, 3))
                      for _ in range(count)]
        def objective(ex):
            return kto_feedback(policy, reference, torch.tensor(ex[0][1]), ex.info["desirable"], .2)

        return evaluate_stage(validation, model=model, mode="dpo", validation_objective=objective,
                              example_weight=lambda _: 1, tokenizer=None, limit=1,
                              args=SimpleNamespace(preference="kto"), rollout=None, tasks=None)

    correct = evaluate(1)
    assert correct["kto_undesirable_win_rate"] == 1.
    enforce_gates("candidate", dict(objective="kto", after=dict(validation=correct)), preference_gates())
    incorrect = evaluate(0)
    assert incorrect["preference_win_rate"] == 6 / 9
    assert incorrect["kto_undesirable_win_rate"] == 0.
    with pytest.raises(GateRejected, match="kto_undesirable_win_rate"):
        enforce_gates("candidate", dict(objective="kto", after=dict(validation=incorrect)), preference_gates())


def test_orpo_chosen_nll_and_odds():
    policy = torch.tensor([-2., -6.], requires_grad=True)
    loss, gap = preference_loss("orpo", policy, None, .2, torch.tensor([2., 3.]), 0.)
    p = torch.tensor([-1., -2.]).exp()
    expected = torch.logit(p)
    torch.testing.assert_close(gap, expected[0] - expected[1])
    torch.testing.assert_close(loss, 1. - .2 * gap.sigmoid().log())
    loss.backward()
    assert policy.grad[0] < 0 < policy.grad[1]
