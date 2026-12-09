from types import SimpleNamespace

import pytest
import torch

from tasks.rl.policy_eval import _run_task_eval, evaluate_policy


def test_policy_eval_rejects_missing_candidates():
    tokenizer = SimpleNamespace(get_stop_token_ids=lambda: [99], decode=lambda ids: str(ids))
    engine = SimpleNamespace(generate_batch=lambda *_args, **_kwargs: ([[10, 99]], None))
    args = SimpleNamespace(device_batch_size=2, seed=42, reasoning_mode=False)

    with pytest.raises(RuntimeError, match="returned 1 candidates, expected 2"):
        list(_run_task_eval(
            [object()], tokenizer, engine, args=args, ddp_rank=0, ddp_world_size=1,
            render_rollout_prompt=lambda _: [10], stable_seed=lambda *_: 42, max_examples=1,
            num_samples=2, max_completion_tokens=4, temperature=1.0, top_k=0,
        ))


def test_policy_eval_scores_answer_and_generation_separately():
    class Task(list):
        def evaluate(self, _conversation, completion):
            return completion == "[2, 2, 2]"

    model = torch.nn.Identity()
    tokenizer = SimpleNamespace(get_stop_token_ids=lambda: [99], decode=lambda ids: str(ids))
    engine = SimpleNamespace(generate_batch=lambda *_args, **_kwargs: (
        [[10, 1], [10, 2, 2, 2, 99]], None,
    ))
    args = SimpleNamespace(
        device_batch_size=2, seed=42, reasoning_mode=False, eval_num_samples=2,
        eval_examples=1, max_new_tokens=4, eval_temperature=1.0, eval_top_k=0,
    )
    result = evaluate_policy(
        model, Task([object()]), tokenizer, engine, args=args, device="cpu", ddp=False,
        ddp_rank=0, ddp_world_size=1, render_rollout_prompt=lambda _: [10],
        stable_seed=lambda *_: 42, evaluation_generation_sampling_contract={},
    )
    assert result["pass@1"] == 0
    assert result["pass@2"] == 1
    assert result["eval_responses"] == 2
    assert result["normal_stop_rate"] == 0.5
    assert result["average_response_tokens"] == 2
    assert result["response_token_bigram_repetition_rate"] == 0.5
