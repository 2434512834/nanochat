from types import SimpleNamespace

import pytest
import torch

from chat.engine import Engine
from tasks.rl.policy_eval import _run_task_eval, evaluate_policy


def test_policy_eval_rejects_missing_candidates():
    tokenizer = SimpleNamespace(get_stop_token_ids=lambda: [99], decode=lambda ids: str(ids))
    engine = SimpleNamespace(generate_batch=lambda *_args, **_kwargs: ([[10]], None, [99]))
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
    def generate_batch(_tokens, *, return_terminal_token_ids, **_kwargs):
        assert return_terminal_token_ids
        return [[10, 1], [10, 2, 2, 2]], None, [None, 99]

    engine = SimpleNamespace(generate_batch=generate_batch)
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


def test_policy_eval_reports_stop_without_adding_terminal_to_scoring_text():
    class StopModel(torch.nn.Module):
        config = SimpleNamespace(
            sequence_len=4, vocab_size=3, n_kv_head=1, n_head=1, n_embd=2, n_layer=1,
        )
        compute_dtype = torch.float32

        def get_device(self):
            return torch.device("cpu")

        def forward(self, ids, *, kv_cache, logits_to_keep, skip_logits=False):
            token = int(kv_cache.get_pos() > 0) + 1
            kv_cache.advance(ids.size(1))
            positions = 0 if skip_logits else logits_to_keep
            logits = torch.full((ids.size(0), positions, self.config.vocab_size), -100.0)
            logits[..., token] = 0.0
            return logits

    class Task(list):
        def evaluate(self, _conversation, completion):
            return completion == "[1]"

    model = StopModel()
    tokenizer = SimpleNamespace(get_stop_token_ids=lambda: [2], decode=lambda ids: str(ids))
    engine = Engine(model, tokenizer)
    args = SimpleNamespace(
        device_batch_size=1, seed=42, reasoning_mode=False, eval_num_samples=1,
        eval_examples=1, max_new_tokens=2, eval_temperature=0.0, eval_top_k=0,
    )
    contract = {"include_terminal_tokens": False}
    for limit, expected_stop_rate in ((2, 1.0), (1, 0.0)):
        args.max_new_tokens = limit
        result = evaluate_policy(
            model, Task([object()]), tokenizer, engine, args=args, device="cpu", ddp=False,
            ddp_rank=0, ddp_world_size=1, render_rollout_prompt=lambda _: [0],
            stable_seed=lambda *_: 42, evaluation_generation_sampling_contract=contract,
        )
        assert result["normal_stop_rate"] == expected_stop_rate
        assert result["pass@1"] == 1.0
        assert result["average_response_tokens"] == 1.0
        assert result["evaluation_sampling_contract"] == contract

    rows, masks, logprobs, stops = engine.generate_batch(
        [0], max_tokens=2, temperature=1.0, top_k=1, include_terminal_tokens=True,
        return_logprobs=True, return_terminal_token_ids=True,
    )
    assert rows == [[0, 1, 2]] and masks == [[0, 1, 1]]
    assert logprobs == [[0.0, 0.0, 0.0]] and stops == [2]
