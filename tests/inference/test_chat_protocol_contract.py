import copy
import json
import unittest
from types import SimpleNamespace

import pytest

from nanochat.protocol.chatml import ChatProtocolMixin
from nanochat.runtime.training_contract import build_training_contract
from scripts.sft.chat_sft import parser, select_sft_conversation, validate_sft_resume_contract


@pytest.mark.parametrize("isolation", [{}, {"isolate_conversations": True}])
def test_sft_resume_loads_optimizer_created_at_start_of_run(isolation):
    saved = build_training_contract("chat_sft", {"load_optimizer": 0, **isolation})
    resumed = build_training_contract("chat_sft", {"load_optimizer": 1, **isolation})
    validate_sft_resume_contract(saved, resumed)

    changed = build_training_contract(
        "chat_sft", {"load_optimizer": 1, "isolate_conversations": not isolation}
    )
    with pytest.raises(ValueError, match=r"configuration\.isolate_conversations"):
        validate_sft_resume_contract(saved, changed)

    saved["configuration"]["load_optimizer"] = 1
    with pytest.raises(ValueError, match="fingerprint is invalid"):
        validate_sft_resume_contract(saved, resumed)


def test_sft_isolates_conversations_by_default():
    assert parser.parse_args([]).isolate_conversations
    assert parser.parse_args(["--isolate-conversations"]).isolate_conversations
    assert not parser.parse_args(["--no-isolate-conversations"]).isolate_conversations


def test_isolated_sft_rows_pad_and_leave_the_next_conversation_queued():
    buffered = [([1, 2, 3], [0, 0, 1]), ([1, 4, 5, 6], [0, 0, 0, 1])]
    assert select_sft_conversation(
        buffered, 8, row_has_conversation=False, isolate_conversations=True
    ) == 0
    buffered.pop(0)
    assert select_sft_conversation(
        buffered, 5, row_has_conversation=True, isolate_conversations=True
    ) == -1
    assert select_sft_conversation(
        buffered, 5, row_has_conversation=True, isolate_conversations=False
    ) == 0
    assert select_sft_conversation(
        buffered, 8, row_has_conversation=False, isolate_conversations=True
    ) == 0


def test_reasoning_rollout_scores_full_sft_continuation(tmp_path):
    from nanochat.data_quality.multidomain import normalize_record, verify_completion
    from nanochat.post_training.process_reward import split_process_steps
    from nanochat.post_training.reasoning import (
        decode_rollout_completion,
        parse_reasoning_trace,
        reasoning_reward,
        rollout_assistant_prefill_mode,
    )
    from tasks.multidomain import MultiDomainTask
    from tasks.rl.policy_eval import _run_task_eval

    tokenizer = MergeAwareTokenizer()
    record = normalize_record({
        "id": "sum", "domain": "math", "prompt": "1+1?",
        "verifier": {"type": "exact", "expected": "2"},
        "process_checks": [{
            "target": "thinking",
            "verifier": {"type": "contains", "contains": ["one plus one"]},
        }],
    }, source="test")
    conversation = {"messages": [
        {"role": "user", "content": record["prompt"]},
        {"role": "assistant", "content": "<answer>2</answer>",
         "reasoning_content": "<step>one plus one</step>"},
    ]}
    sft_tokens, _ = tokenizer.render_conversation(conversation)
    prefix = tokenizer.render_for_completion(
        conversation, assistant_prefill_mode=rollout_assistant_prefill_mode(True),
    )
    assert sft_tokens[:len(prefix)] == prefix
    terminal = tokenizer.encode_special("<|im_end|>")
    completion = decode_rollout_completion(
        tokenizer, sft_tokens[len(prefix):-1], reasoning_mode=True, terminal_token_ids={terminal},
    )
    trace = parse_reasoning_trace(completion)
    assert trace.valid and trace.answer == "2"
    assert split_process_steps(completion) == ["one plus one"]
    detail = verify_completion(record, completion)
    assert detail.correct and detail.process_score == 1.0
    assert reasoning_reward(
        completion, correct=detail.correct, process_score=detail.process_score,
        format_bonus=0.125, process_bonus=0.25,
    ) == 1.375
    source = tmp_path / "reasoning.jsonl"
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    task = MultiDomainTask(source)

    def generate(tokens, **kwargs):
        assert tokens == prefix
        return [sft_tokens[:-1]], None

    results = list(_run_task_eval(
        task, tokenizer, SimpleNamespace(generate_batch=generate),
        args=SimpleNamespace(device_batch_size=1, seed=0, reasoning_mode=True),
        ddp_rank=0, ddp_world_size=1,
        render_rollout_prompt=lambda row: tokenizer.render_for_completion(
            row, assistant_prefill_mode=rollout_assistant_prefill_mode(True),
        ),
        stable_seed=lambda *parts: 0,
        max_examples=1, num_samples=1, max_completion_tokens=128, temperature=1.0, top_k=0,
    ))
    assert results[0]["outcomes"] == [{
        "is_correct": True,
        "process_score": 1.0,
        "domain": "math",
        "format_valid": True,
        "thinking_chars": len(trace.thinking),
    }]

    assert rollout_assistant_prefill_mode(False) == "direct"
    assert decode_rollout_completion(
        tokenizer, [ord("2"), terminal], reasoning_mode=False, terminal_token_ids={terminal},
    ) == "2"


class MergeAwareTokenizer(ChatProtocolMixin):
    """Minimal BPE-like tokenizer where two newlines can merge."""

    special = {"<|im_start|>": 1000, "<|im_end|>": 1001, "<think>": 1002, "</think>": 1003}
    _atomic_added_tokens = frozenset(special)

    def encode_special(self, text):
        return self.special[text]

    def get_stop_token_ids(self):
        return {self.encode_special("<|im_end|>")}

    def decode(self, tokens):
        special = {value: key for key, value in self.special.items()}
        special[999] = "\n\n"
        return "".join(special.get(token, chr(token)) for token in tokens)

    def normalize_text(self, text):
        return text

    def _encode_non_control_text(self, text):
        return [999] if text == "\n\n" else [ord(character) for character in text]


class ChatProtocolContractTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = MergeAwareTokenizer()
        self.conversation = {
            "messages": [
                {"role": "user", "content": "1+1?"},
                {"role": "assistant", "content": "2"},
            ],
        }

    def test_task_metadata_is_not_rendered_or_mutated(self):
        full = {
            **self.conversation,
            "multidomain_record": {"verifier": {"expected": "secret"}},
            "letters": ["A", "B"],
            "subject": "math",
        }
        original = copy.deepcopy(full)
        self.assertEqual(
            self.tokenizer.render_conversation(full),
            self.tokenizer.render_conversation(self.conversation),
        )
        self.assertEqual(
            self.tokenizer.render_for_completion(full),
            self.tokenizer.render_for_completion(self.conversation),
        )
        self.assertEqual(full, original)

    def test_direct_completion_is_exact_sft_token_prefix(self):
        ids, mask = self.tokenizer.render_conversation(self.conversation)
        prefix = self.tokenizer.render_for_completion(self.conversation)
        self.assertEqual(ids[: len(prefix)], prefix)
        self.assertEqual(ids[len(prefix)], ord("2"))
        self.assertEqual(mask[len(prefix)], 1)

    def test_thinking_prefill_matches_nonempty_reasoning_prefix(self):
        self.conversation["messages"][-1]["reasoning_content"] = "compute"
        ids, mask = self.tokenizer.render_conversation(self.conversation)
        prefix = self.tokenizer.render_for_completion(
            self.conversation, assistant_prefill_mode="thinking"
        )
        self.assertEqual(ids[: len(prefix)], prefix)
        self.assertEqual(ids[len(prefix)], ord("c"))
        self.assertEqual(mask[len(prefix)], 1)

    def test_payload_validation_still_rejects_unsupported_message_fields(self):
        self.conversation["messages"][0]["unsupported_field"] = []
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            self.tokenizer.render_for_completion(self.conversation)

    def test_sft_options_are_preserved(self):
        self.conversation["sft_options"] = {"truncation": "error", "source": "fixture"}
        with self.assertRaisesRegex(ValueError, "fixture: rendered conversation"):
            self.tokenizer.render_conversation(self.conversation, max_tokens=1)
