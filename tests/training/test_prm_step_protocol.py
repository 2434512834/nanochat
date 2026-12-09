import json
from types import SimpleNamespace

import pytest
import torch

from nanochat.post_training import process_reward
from nanochat.post_training.reasoning import with_reasoning_instruction
from nanochat.post_training.rl_objective import (
    add_process_token_credits,
    has_effective_policy_signal,
    token_level_policy_gradient_sum,
)
from nanochat.post_training.rollout_buffer import RolloutBatch, RolloutBuffer
from scripts.prm.chat_prm import process_checkpoint_is_better
from scripts.prm.rollout_audit import audit_rollouts
from tasks.prm import prm_eval
from tasks.prm.prm_eval import process_reward_metrics


def trace(body):
    return f"<think>{body}</think>\n<answer>42</answer>"


def test_strict_steps_use_tags_instead_of_line_breaks():
    assert process_reward.split_process_steps(
        trace("<step>set x\nthen substitute</step><step>compute</step><step>check</step>")
    ) == ["set x\nthen substitute", "compute", "check"]
    with pytest.raises(process_reward.ProcessStepParseError, match="invalid_reasoning_trace"):
        process_reward.split_process_steps("first\nsecond")


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("<step> </step><step>later</step>", "empty_step"),
        ("<step><step>nested</step></step>", "nested_or_malformed_step"),
        ("<step>valid</step><step>incomplete", "incomplete_or_malformed_step"),
        ("<step>valid</step>extra<step>later</step>", "text_outside_steps"),
        ("untagged", "text_outside_steps"),
    ],
)
def test_invalid_step_discards_whole_completion(body, reason):
    result = process_reward.score_process_completion(None, None, {}, trace(body))
    assert result["status"] == "unscored"
    assert result["reason"] == reason
    assert result["mean_step_score"] is None


def test_distinguishes_decoding_and_prm_context_truncation(monkeypatch):
    completion = trace("<step>one\ntwo</step><step>three</step>")
    assert (
        process_reward.score_process_completion(
            None, None, {}, completion, generation_truncated=True
        )["reason"]
        == "generation_truncated"
    )

    def build_batch(tokenizer, examples, **kwargs):
        assert [example["response"] for example in examples] == ["one\ntwo", "one\ntwo\nthree"]
        assert kwargs["allow_response_truncation"] is False
        raise process_reward.AssistantResponseTooLong

    monkeypatch.setattr(process_reward, "build_process_step_batch", build_batch)
    result = process_reward.score_process_completion(
        None,
        None,
        {"messages": [{"role": "user", "content": "problem"}]},
        completion,
        max_seq_len=16,
        device="cpu",
    )
    assert result["reason"] == "prm_response_truncated"


def test_scores_one_probability_per_logical_step(monkeypatch):
    def build_batch(tokenizer, examples, **kwargs):
        assert [example["response"] for example in examples] == ["one\ntwo", "one\ntwo\nthree"]
        return SimpleNamespace(inputs=None, targets=None, truncated_response_count=0)

    def model(inputs, targets):
        return torch.tensor([0.0, 0.0])

    monkeypatch.setattr(process_reward, "build_process_step_batch", build_batch)
    result = process_reward.score_process_completion(
        model,
        None,
        {"messages": [{"role": "user", "content": "problem"}]},
        trace("<step>one\ntwo</step><step>three</step>"),
        max_seq_len=16,
        device="cpu",
    )
    assert result["status"] == "scored"
    assert result["step_scores"] == [0.5, 0.5]


def test_step_credits_align_sampled_bytes_and_survive_policy_replay():
    chunks = [
        b"<step>", b"\xe4", b"\xb8\x80", b"</step>\n", b"<step>", b"two", b"</step>",
        b"</think>", b"<answer>42</answer>",
    ]
    text = "<think>\n" + b"".join(chunks).decode("utf-8")
    tokenizer = SimpleNamespace(decode_single_token_bytes=chunks.__getitem__)
    scores = [0.75, 0.25]
    credits = process_reward.process_step_token_credits(
        tokenizer, list(range(10)), text, scores,
        terminal_token_ids={9}, weight=0.5, reference_mean=0.5,
    )
    expected = [0.125, 0.125, 0.125, 0, -0.125, -0.125, -0.125, 0, 0, 0]
    assert credits == expected

    buffer = RolloutBuffer()
    for credit_row in ([0, *credits], [0, 0]):
        indices = torch.zeros((1, len(credit_row)), dtype=torch.long)
        targets = indices.clone()
        targets[:, 0] = -1
        buffer.append(RolloutBatch(
            inputs=indices, targets=targets, rewards=torch.zeros(1), advantages=torch.zeros(1),
            valid_mask=targets >= 0, process_token_credits=torch.tensor([credit_row], dtype=torch.float32),
        ))

    first, second = buffer.minibatches(1)
    advantages = add_process_token_credits(first.advantages, first.process_token_credits)
    assert has_effective_policy_signal(advantages, first.valid_mask)
    assert not second.process_token_credits.any()
    logp = torch.zeros_like(advantages, requires_grad=True)
    objective, count = token_level_policy_gradient_sum(logp, advantages, first.valid_mask)
    (-objective).backward()
    assert count == 10
    torch.testing.assert_close(logp.grad, -torch.tensor([[0, *expected]]))


@pytest.mark.parametrize("replacement", [b"<step>x</step></think>", b"\xff"])
def test_step_credit_rejects_unalignable_tokenization(replacement):
    tokenizer = SimpleNamespace(decode_single_token_bytes=[replacement, b"<answer>42</answer>"].__getitem__)
    assert process_reward.process_step_token_credits(
        tokenizer, [0, 1], "<think>\n<step>x</step></think><answer>42</answer>", [1],
        terminal_token_ids=set(), weight=0.5, reference_mean=0.5,
    ) is None


def test_unverifiable_step_remains_in_explicit_prefix_context(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_text(
        json.dumps(
            {
                "prompt": "calculate",
                "steps": [
                    {"text": "mistake", "audit_label": "introduces_error"},
                    {"text": "unclear", "prefix": "replacement", "audit_label": "unverifiable"},
                    {"text": "detected", "audit_label": "detects_error"},
                    {"text": "fixed", "audit_label": "corrects_error"},
                ],
            }
        ),
        encoding="utf-8",
    )
    records = process_reward.normalize_process_records(path)
    assert [record["label"] for record in records] == [0.0, 1.0, 1.0]
    assert records[1]["response"] == "replacement\nunclear\ndetected"


def test_error_metrics_and_checkpoint_tie_break():
    ranking = process_reward_metrics([0.9, 0.6, 0.6, 0.1], [1, 0, 1, 0])["ranking"]
    assert ranking["error_average_precision"] == pytest.approx(5 / 6)
    assert ranking["error_recall"] == 0.5
    best = {"best_val_loss": 0.2, "best_error_average_precision": 0.7}
    assert process_checkpoint_is_better(0.19, 0.1, **best)
    assert process_checkpoint_is_better(0.2000001, 0.8, **best)
    assert not process_checkpoint_is_better(0.21, 0.9, **best)


@pytest.mark.parametrize("field,value", [("label", 1), ("label", 0), ("correct", False)])
def test_unverifiable_step_rejects_conflicting_supervision(tmp_path, field, value):
    path = tmp_path / "steps.jsonl"
    step = {"text": "unclear", "audit_label": "unverifiable", field: value}
    path.write_text(json.dumps({"prompt": "calculate", "steps": [step]}), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"steps\[0\]: {field} conflicts"):
        process_reward.normalize_process_records(path)


def test_first_error_metrics_exclude_unknown_prior_steps(tmp_path, monkeypatch):
    path = tmp_path / "steps.jsonl"

    def step(label):
        return {"text": label, "audit_label": label}

    rows = [
        [step("unverifiable"), step("introduces_error")],
        [step("introduces_error"), step("unverifiable"), step("corrects_error")],
        [{"text": "legacy", "label": 1}, step("introduces_error")],
    ]
    path.write_text(
        "\n".join(json.dumps({"prompt": "calculate", "steps": steps}) for steps in rows),
        encoding="utf-8",
    )
    dataset = process_reward.normalize_process_records(path)
    assert len(dataset) == 5

    def build_batch(_tokenizer, examples, **_kwargs):
        return SimpleNamespace(labels=torch.tensor([example["label"] for example in examples]))

    def loss(_model, batch):
        return SimpleNamespace(
            loss=torch.tensor(0.1), probabilities=batch.labels, accuracy=torch.ones_like(batch.labels)
        )

    monkeypatch.setattr(prm_eval, "build_process_step_batch", build_batch)
    monkeypatch.setattr(prm_eval, "process_step_loss", loss)
    metrics = prm_eval.evaluate_process_reward_model(
        torch.nn.Identity(), None, dataset, max_seq_len=32, examples_per_step=1,
        max_examples=0, allow_response_truncation=False, device="cpu",
    )
    assert metrics["first_error"] == {"trajectories_with_labeled_error": 3, "exact_matches": 1}
    assert metrics["first_error_localization_coverage"] == pytest.approx(1 / 3)
    assert metrics["first_error_unverifiable_trajectories"] == 2
    assert metrics["first_error_exact_match_rate"] == 1.0


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_validation_prefers_bce(label):
    ranking = process_reward_metrics([0.1, 0.9], [label, label])["ranking"]
    assert ranking["error_average_precision"] is None
    best = {"best_val_loss": 0.2, "best_error_average_precision": None}
    assert process_checkpoint_is_better(0.1999999, None, **best)
    assert not process_checkpoint_is_better(0.2, None, **best)


def test_prm_audit_matches_group_reward_and_preserves_failed_group_advantages():
    def candidate(text, process_correct):
        return {
            "completion": text,
            "correct": True,
            "verifier_reward": 1,
            "answer": "42",
            "process_correct": process_correct,
        }

    good, bad, invalid = (
        candidate("good", True),
        candidate("bad", False),
        candidate("invalid", False),
    )
    groups = [
        {"conversation": {}, "candidates": [good, bad]},
        {"conversation": {}, "candidates": [good, invalid]},
    ]

    def scorer(_conversation, completion, _truncated):
        score = {"good": 0.9, "bad": 0.1, "invalid": None}[completion]
        return {
            "reason": None if score is not None else "invalid_reasoning_trace",
            "steps": int(score is not None),
            "mean_step_score": score,
        }

    report = audit_rollouts(groups, scorer=scorer, weight=0.25, reference_mean=0.5)
    assert report["coverage"] == 0.75
    assert report["fully_scored_groups"] == 1
    assert report["same_answer_pair_ordering"] == {"verifier_tied": 1, "mixed_correct": 1}
    assert report["max_unavailable_advantage_change"] == 0


def test_step_protocol_prompt_is_independent_of_reward():
    conversation = {"messages": [{"role": "user", "content": "Solve"}]}
    assert (
        "<step>"
        in with_reasoning_instruction(conversation, process_steps=True)["messages"][0]["content"]
    )
    assert "<step>" not in with_reasoning_instruction(conversation)["messages"][0]["content"]
