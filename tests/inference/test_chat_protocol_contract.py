import copy
import unittest

import pytest

from chat.chat_protocol import ChatProtocolMixin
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

class MergeAwareTokenizer(ChatProtocolMixin):
    """Minimal BPE-like tokenizer where two newlines can merge."""

    special = {"<|im_start|>": 1000, "<|im_end|>": 1001, "<think>": 1002, "</think>": 1003}
    _atomic_added_tokens = frozenset(special)

    def encode_special(self, text):
        return self.special[text]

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
