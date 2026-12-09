import copy
import json

import pytest
import tiktoken
import torch

from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.post_training.process_reward import build_process_head
from nanochat.post_training.reasoning import with_reasoning_instruction
from nanochat.post_training.sft_process import (
    LabeledProcessPrefix,
    ProcessStepSampler,
    add_process_head_group,
    capture_process_sft_state,
    gpt_optimizer_warm_start,
    joint_sft_loss_sums,
    load_process_sft_data,
    require_disjoint_joint_splits,
    restore_process_sft_state,
)
from nanochat.post_training.sft_records import normalize_record
from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, TOKENIZER_ADDED_TOKENS, RustBPETokenizer
from tasks.sft.behavior_eval import evaluate_cases


def make_tokenizer():
    return RustBPETokenizer(tiktoken.Encoding(
        name="sft_process_test", pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={name: 256 + i for i, name in enumerate(TOKENIZER_ADDED_TOKENS)},
    ))


def test_cot_options_preserve_demo_mask_and_step_protocol():
    row = normalize_record({
        "messages": [
            {"role": "user", "content": "Example: 2+2=4. Now solve 1+1."},
            {"role": "assistant", "reasoning_content": "<step>1+1=2</step>", "content": "<answer>2</answer>"},
        ],
        "sft_options": {"cot_prompt_mode": "few_shot", "cot_output_format": "structured"},
    })
    assert row["sft_options"]["cot_prompt_mode"] == "few_shot"
    assert row["sft_options"]["cot_output_format"] == "structured"
    _, mask, regions = make_tokenizer().render_conversation(row, include_regions=True)
    assert all(not keep for keep, region in zip(mask, regions) if region == "user")
    assert all(keep for keep, region in zip(mask, regions) if region in {"reasoning", "answer"})
    prompt = with_reasoning_instruction(row, structured=True, process_steps=True)["messages"][0]["content"]
    assert "[理解]" in prompt and "<step>" in prompt
    with pytest.raises(ValueError, match="cot_output_format"):
        normalize_record({**row, "sft_options": {"cot_output_format": "wrong"}})


def test_process_prefixes_leave_unknown_steps_as_context_and_enforce_split(tmp_path):
    tokenizer = make_tokenizer()
    path = tmp_path / "process.jsonl"
    record = {"prompt": "What is 1+1?", "problem_id": "arithmetic", "steps": [
        {"text": "Add the two ones.", "audit_label": "valid_step"},
        {"text": "Could have a carry.", "audit_label": "unverifiable"},
        {"text": "1+1=3.", "audit_label": "introduces_error"},
    ]}
    path.write_text(json.dumps(record), encoding="utf-8")
    dataset = load_process_sft_data(path, tokenizer, max_seq_len=160, require_both_classes=True)
    assert [step.label for step in dataset.steps] == [1, 0]
    assert dataset.audit["unverifiable_steps"] == 1
    first, second = [tokenizer.decode(list(step.tokens)) for step in dataset.steps]
    assert first.endswith("<think>\n<step>Add the two ones.</step>")
    assert second.endswith("<step>Could have a carry.</step>\n<step>1+1=3.</step>")
    sampler = ProcessStepSampler(dataset, seed=17)
    assert sampler.batch(0, 5)[2:] == sampler.batch(2, 3)
    heldout = tmp_path / "val.jsonl"
    heldout.write_text(json.dumps({**record, "prompt": "Paraphrase of the same problem"}), encoding="utf-8")
    val = load_process_sft_data(heldout, tokenizer, max_seq_len=160)
    with pytest.raises(ValueError, match="train/validation leakage"):
        require_disjoint_joint_splits([], [], dataset, val)
    with pytest.raises(ValueError, match="process prefix has"):
        load_process_sft_data(path, tokenizer, max_seq_len=8)
    path.write_text("\n".join([json.dumps(record)] * 2), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate labeled prefix"):
        load_process_sft_data(path, tokenizer, max_seq_len=160)


@pytest.mark.parametrize("loss_impl", ["full", "chunked_valid_only"])
def test_joint_ce_bce_share_a_forward_and_accumulate_by_separate_denominators(loss_impl):
    torch.manual_seed(1)
    gpt = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=16))
    gpt.init_weights()
    head = build_process_head(gpt.config.n_embd, zero_init=False)
    x = torch.randint(32, (2, 8), dtype=torch.int32)
    y = torch.tensor([[1, 2, 3, 4, -1, -1, -1, -1], [5, -1, -1, -1, -1, -1, -1, -1]])
    weights = torch.ones_like(y, dtype=torch.float32)
    weights[:, 0] = 2.0
    prefixes = [LabeledProcessPrefix((3, 4, 5), 1), LabeledProcessPrefix((2, 6, 7, 8), 0)]
    count = []
    handle = gpt.transformer.h[0].register_forward_hook(lambda *_: count.append(1))
    ce, bce, _ = joint_sft_loss_sums(
        gpt, head, x, y, prefixes, pad_token_id=0, pos_weight=2.0, loss_impl=loss_impl,
        token_weights=weights,
    )
    handle.remove()
    assert len(count) == 1
    torch.testing.assert_close(ce, gpt(x, y, loss_reduction="sum", loss_impl=loss_impl, token_weights=weights))
    trunk_gradient, head_gradient, lm_gradient = torch.autograd.grad(
        bce, (gpt.transformer.wte.weight, head.weight, gpt.lm_head.weight), allow_unused=True,
    )
    assert trunk_gradient.abs().sum() > 0 and head_gradient.abs().sum() > 0
    assert lm_gradient is None

    states = []
    for width in (2, 1):
        model, scorer = copy.deepcopy(gpt), copy.deepcopy(head)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        add_process_head_group(optimizer, scorer, lr=2e-3)
        for i in range(0, 2, width):
            ce, bce, _ = joint_sft_loss_sums(
                model, scorer, x[i:i + width], y[i:i + width], prefixes[i:i + width],
                pad_token_id=0, pos_weight=2.0, loss_impl=loss_impl, token_weights=weights[i:i + width],
            )
            (ce / 5 + 0.3 * bce / 2).backward()
        optimizer.step()
        states.append((model.state_dict(), scorer.state_dict()))
    torch.testing.assert_close(states[0], states[1], rtol=1e-5, atol=1e-6)


def test_process_checkpoint_requires_authenticated_head_and_matching_cursor():
    device = torch.device("cpu")
    backbone = torch.nn.Linear(3, 3)
    head = build_process_head(3, zero_init=False)
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=1e-3)
    add_process_head_group(optimizer, head, lr=2e-3)
    with pytest.raises(ValueError, match="already in"):
        add_process_head_group(optimizer, head, lr=2e-3)
    (backbone(torch.ones(2, 3)).sum() + head(torch.ones(2, 3)).sum()).backward()
    optimizer.step()
    state = capture_process_sft_state(head, cursor=8, step=2, device=device, scaler=None)
    payload = {**optimizer.state_dict(), "sft_process_state": state}
    warm_start = gpt_optimizer_warm_start(payload)
    assert len(warm_start["param_groups"]) == 1 and len(warm_start["state"]) == 2
    target = build_process_head(3, zero_init=True)
    with pytest.raises(ValueError, match="authenticated process head"):
        restore_process_sft_state(None, target, cursor=8, step=2, device=device, scaler=None)
    with pytest.raises(ValueError, match="cursor"):
        restore_process_sft_state(state, target, cursor=4, step=2, device=device, scaler=None)
    restore_process_sft_state(state, target, cursor=8, step=2, device=device, scaler=None)
    torch.testing.assert_close(target.state_dict(), head.state_dict(), rtol=0, atol=0)


def test_individual_step_accuracy_counts_missing_steps():
    verifier = lambda expected: {"type": "exact", "expected": expected}
    case = {"id": "a", "kind": "reasoning", "prompt": "add", "cot_output_format": "structured",
            "answer_verifier": verifier("2"), "step_verifiers": [verifier("one"), verifier("two")]}
    report = evaluate_cases([case], lambda *_args, **_kwargs: "<think><step>one</step></think><answer>2</answer>")
    assert report["metrics"]["reasoning_step_accuracy"] == 0.5
    assert report["sample_counts"]["reasoning_step_accuracy"] == 2
    assert report["cases"][0]["step_correct"] == [True, False]
