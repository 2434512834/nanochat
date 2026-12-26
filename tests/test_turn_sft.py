import json

import pytest

from scripts.qwen_turn_sft import examples


class Tokenizer:
    eos_token_id = 2
    all_special_ids = (1, 2)

    def encode(self, text, **kwargs):
        return list(text.encode())

    def apply_chat_template(self, history, **kwargs):
        return [1] + [token for row in history for token in self.encode(row["content"])]


def test_assistant_turns_are_disjoint():
    raw = json.dumps(
        {
            "messages": [
                {"role": r, "content": c}
                for r, c in zip(
                    ["user", "assistant", "user", "assistant"], ["a", "b", "c", "d"]
                )
            ]
        }
    ).encode()
    assert examples(raw, Tokenizer(), 5) == [
        ([1, 97, 98], [-100, 98, 2]),
        ([1, 97, 98, 99, 100], [-100, -100, -100, 100, 2]),
    ]
    with pytest.raises(ValueError, match="exceeds"):
        examples(raw, Tokenizer(), 4)
    for case in [
        b"",
        b"{}",
        raw.replace(b'"d"', b'"\\u0001"'),
        raw.replace(b'"user"', b'"system"'),
    ]:
        with pytest.raises(ValueError):
            examples(case, Tokenizer(), 9)
