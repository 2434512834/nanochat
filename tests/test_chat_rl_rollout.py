import pytest

from scripts.chat_rl_rollout import tensorize_rollouts


def _sample(ids, masks, reason, terminal=None):
    return {
        "finish_reason": reason,
        "generated_count": len(ids),
        "last_token_id": ids[-1],
        "terminal_token_id": terminal,
        "generated_token_ids": ids,
        "generated_sample_masks": masks,
    }


def test_rl_targets_include_sampled_eos_and_exclude_prompt_tool_and_padding():
    sequences, inputs, targets = tensorize_rollouts(
        [10, 11], [
            _sample([20, 21, 99], [1, 0, 1], "eos", terminal=99),
            _sample([30, 31], [1, 1], "length"),
        ], pad_token=99, device="cpu",
    )
    assert sequences == [[10, 11, 20, 21, 99], [10, 11, 30, 31]]
    assert inputs.tolist() == [[10, 11, 20, 21], [10, 11, 30, 31]]
    assert targets.tolist() == [[-1, 20, -1, 99], [-1, 30, 31, -1]]


def test_rl_rejects_mismatched_terminal_metadata():
    with pytest.raises(ValueError, match="terminal"):
        tensorize_rollouts([10], [_sample([99], [1], "bos", terminal=98)], 99, "cpu")
