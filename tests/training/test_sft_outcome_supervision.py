import pytest
import tiktoken
import torch

from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime.training_contract import build_training_contract
from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, TOKENIZER_ADDED_TOKENS, RustBPETokenizer
from scripts.sft.chat_sft import render_sft_training_targets, validate_sft_resume_contract


def test_gold_outcome_marks_only_shifted_answer_targets_and_changes_loss():
    tokenizer = RustBPETokenizer(tiktoken.Encoding(
        name="outcome_fixture", pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={token: 256 + i for i, token in enumerate(TOKENIZER_ADDED_TOKENS)},
    ))
    example = {"messages": [
        {"role": "user", "content": "2+3?"},
        {"role": "assistant", "reasoning_content": "Combine 2 and 3", "content": "<answer>5</answer>"},
    ]}
    ids, ordinary = render_sft_training_targets(tokenizer, example, max_tokens=128, outcome_supervision=False)
    weighted_ids, weighted = render_sft_training_targets(
        tokenizer, example, max_tokens=128, outcome_supervision=True,
    )
    assert ids == weighted_ids
    assert [value > 0 for value in weighted] == [value > 0 for value in ordinary]
    assert tokenizer.decode([token for token, value in zip(ids, weighted, strict=True) if value == 2]) == "<answer>5</answer>"

    model = GPT(GPTConfig(
        sequence_len=128, vocab_size=tokenizer.get_vocab_size(), n_layer=1, n_head=2, n_kv_head=1, n_embd=16,
    ))
    model.init_weights()
    inputs = torch.tensor([ids[:-1]])
    targets = torch.tensor([[token if mask else -1 for token, mask in zip(ids[1:], ordinary[1:], strict=True)]])
    outcome_mask = torch.tensor([weighted[1:]]) == 2
    weights = 1.0 + 0.5 * outcome_mask.float()
    per_token = model(inputs, targets, loss_reduction="none").reshape_as(targets)
    expected = per_token.sum() + 0.5 * per_token[outcome_mask].sum()
    actual = model(inputs, targets, loss_reduction="sum", token_weights=weights)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert model.lm_head.weight.grad.abs().sum().item() > 0


def test_exact_resume_rejects_a_changed_outcome_weight():
    original = build_training_contract("chat_sft", {"outcome_supervision_weight": 0.5})
    validate_sft_resume_contract(original, original)
    for changed in ({}, {"outcome_supervision_weight": 0.8}):
        with pytest.raises(ValueError, match="outcome_supervision_weight"):
            validate_sft_resume_contract(original, build_training_contract("chat_sft", changed))
