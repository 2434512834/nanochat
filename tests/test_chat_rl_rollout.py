import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from scripts.chat_rl_rollout import policy_logp, tensorize_rollouts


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


def test_policy_logp_sparse_actions_preserve_masked_loss_and_gradients():
    torch.manual_seed(13)
    model = GPT(GPTConfig(sequence_len=8, vocab_size=128, n_layer=2, n_head=1,
                          n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    metadata = [
        _sample([20, 21, 99], [1, 0, 1], "eos", terminal=99),
        _sample([30, 98], [0, 1], "bos", terminal=98),
    ]
    _, inputs, targets = tensorize_rollouts([10, 11], metadata, pad_token=99, device="cpu")
    sampled = sum(sum(row["generated_sample_masks"]) for row in metadata)
    assert sampled == 3 and targets.numel() == 8
    advantages = torch.tensor([[0.5], [-0.5]])
    projected = []

    def track_rows(module, args):
        projected.append(args[0].numel() // args[0].size(-1))

    with model.lm_head.register_forward_pre_hook(track_rows):
        dense = policy_logp(model, inputs, targets)
        (-(dense * advantages).sum() / sampled).backward()
        gradients = {name: param.grad.clone() for name, param in model.named_parameters()
                     if param.grad is not None}
        model.zero_grad(set_to_none=True)
        sparse = policy_logp(model, inputs, targets, sampled_tokens=sampled)
        (-(sparse * advantages).sum() / sampled).backward()
    assert projected == [8, 3]
    assert sparse.shape == inputs.shape and (sparse[targets == -1] == 0).all()
    torch.testing.assert_close(sparse, dense, atol=1e-5, rtol=1e-5)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, gradients.get(name), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("sampled", [0, 2])
def test_policy_logp_keeps_dense_call_for_empty_and_full_passes(sampled):
    inputs = torch.tensor([[1, 2]])
    targets = inputs if sampled else torch.full_like(inputs, -1)

    def dense_only(x, y, *, loss_reduction):
        assert x is inputs and y is targets and loss_reduction == "none"
        return torch.tensor([1., 2.], requires_grad=True) * y.flatten().ne(-1)

    result = policy_logp(dense_only, inputs, targets, sampled_tokens=sampled)
    assert result.requires_grad and result.tolist() == ([[-1., -2.]] if sampled else [[0., 0.]])
