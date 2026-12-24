"""CPU-only checks of native DPO token boundaries, reference scores and tie semantics."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from eval.stage_metrics import evaluate_post, evaluate_stage
from nanochat.gpt import GPT
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.objectives import make_objective
from scripts import post_train
from test_checkpoint_manager import make_tokenizer, small_config


CPU = torch.device("cpu")
BETA = 0.25
HISTORY = [
    {"role": "user", "content": "一"},
    {"role": "assistant", "content": "历史"},
    {"role": "user", "content": "二"},
]


def _model(tok, seed):
    config = small_config(tok)
    config.sequence_len = 64
    config.compute_dtype = "float32"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = GPT(config)
        net.init_weights()
        net.configure_attention_backend(CPU, "sdpa")
    return net


def _objective(policy, reference, skip=False):
    args = SimpleNamespace(preference="dpo", beta=BETA, simpo_margin=0, skip_prompt_logits=skip)
    return make_objective("dpo", policy, reference, args, CPU)


@pytest.mark.parametrize("chosen,rejected", [("aa中b", "aa"), ("aa", "aa中b")])
def test_multiturn_dpo_exact_limit_and_single_branch_overflow(chosen, rejected):
    tok = make_tokenizer()
    row = dict(prompt=HISTORY, chosen=chosen, rejected=rejected)
    prefix = tok.render_for_completion({"messages": HISTORY + [{"role": "assistant", "content": ""}]})
    replies = [tok.encode(chosen), tok.encode(rejected)]
    end = tok.encode_special("<|assistant_end|>")
    assert end in prefix and sorted(map(len, replies)) == [1, 5]
    limit = len(prefix) + max(map(len, replies))
    (pair,) = encode_row(row, "dpo", tok, limit)
    for (ids, labels), reply in zip(pair, replies, strict=True):
        assert ids == prefix + reply
        assert labels == [-100] * (len(prefix) - 1) + reply + [end]
    # Even if the first branch fits, the pair may not be truncated or partly emitted.
    with pytest.raises(ValueError, match="exceeds"):
        next(encode_row(row, "dpo", tok, limit - 1))


@pytest.mark.parametrize("skip", [False, True])
def test_dpo_margin_and_gradient_from_independent_response_logps(skip):
    tok = make_tokenizer()
    policy, reference = _model(tok, 23), _model(tok, 47).eval()
    row = dict(prompt=HISTORY, chosen="aa中b", rejected="aa")
    (pair,) = encode_row(row, "dpo", tok, 64)

    def gap(net):
        # Build a separate oracle without using the training labels or CE helper.
        scores = []
        for key in ("chosen", "rejected"):
            content = row[key]
            prompt = tok.render_for_completion(
                {"messages": HISTORY + [{"role": "assistant", "content": content}]}
            )
            reply = tok.encode(content)
            targets = torch.tensor(reply + [tok.encode_special("<|assistant_end|>")])
            logits = net(torch.tensor([prompt + reply]))[0, len(prompt) - 1 :]
            scores.append(logits.log_softmax(-1)[torch.arange(len(targets)), targets].sum())
        return scores[0] - scores[1]

    with torch.no_grad():
        baseline = gap(reference)
    expected_margin = BETA * (gap(policy) - baseline)
    assert baseline.abs() > 0 and expected_margin.abs() > 0
    expected_loss = F.softplus(-expected_margin)
    (grad,) = torch.autograd.grad(expected_loss, policy.lm_head.weight)
    objective = _objective(policy, reference, skip)
    loss, margin = objective(pair)
    torch.testing.assert_close((loss, margin), (expected_loss, expected_margin))
    torch.testing.assert_close(objective(pair[::-1])[1], -margin)
    loss.backward()
    assert grad.norm() > 0 and all(p.grad is None for p in reference.parameters())
    torch.testing.assert_close(policy.lm_head.weight.grad, grad)


@pytest.mark.parametrize("tied", [True, False])
def test_stage_half_credit_and_post_strict_win_rate(tied):
    tok = make_tokenizer()
    model, ref = _model(tok, 23), _model(tok, 23 if tied else 47).eval()
    row = dict(prompt="问", chosen="aa中b", rejected="aa")
    (pair,) = encode_row(row, "dpo", tok, 64)
    objective = _objective(model, ref)
    margins = []

    def capture(example):
        loss, margin = objective(example)
        margins.append(float(margin))
        return loss, margin

    stage = evaluate_stage(
        [pair, pair[::-1]],
        model=model,
        mode="dpo",
        validation_objective=capture,
        example_weight=lambda _: 1,
        tokenizer=tok,
        limit=64,
        args=None,
        rollout=None,
        tasks=None,
    )
    post_pair = post_train.encode(row, "dpo", tok, 64)
    with torch.no_grad():
        valid = [(p, post_train.margin(ref, p).item()) for p in (post_pair, post_pair[::-1])]
    general = post_train.encode({"text": "abc"}, "cpt", tok, 64)
    post = evaluate_post(model, valid, [(general[0], 3)], BETA)
    assert model.training
    assert len(margins) == 2 and margins[0] == -margins[1]
    tie_rate = margins.count(0.0) / len(margins)
    assert tie_rate == float(tied)
    assert stage["preference_accuracy"] == 0.5
    extra = {k: v for k, v in stage.items() if k not in ("loss", "preference_accuracy")}
    assert extra == {"preference_margin": sum(margins) / 2, "preference_tie_rate": tie_rate}
    assert post["reward_accuracy"] == (0 if tied else 0.5)
    assert post["chosen_win_rate"] == 0.5
    assert post["reward_accuracy"] == sum(m > 0 for m in margins) / len(margins)
    assert post["reward_accuracy"] == stage["preference_accuracy"] - 0.5 * tie_rate
