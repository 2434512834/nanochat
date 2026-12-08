import json

import pytest

from nanochat.data_quality.text_cleaning import (
    TOKENIZER_RESERVED_STRINGS,
    escape_tokenizer_reserved_strings,
    normalize_nfc_casefold_key,
    normalize_pretrain_text,
    semantic_text_key,
)
from nanochat.data_quality.data_poisoning import detect_semantic_poisoning, scan_backdoor_triggers
from nanochat.data_quality.multidomain import normalize_record as normalize_rl_record
from nanochat.data_quality.unicode_controls import UnicodeFormatControlError
from nanochat.post_training.sft_records import normalize_record
from tasks.local_sft import LocalSFT


@pytest.mark.parametrize("control", ["\u200b", "\u202d", "\u202e", "\u2060", "\u2066"])
def test_training_text_rejects_blocked_format_controls(control):
    text = f"前缀{control}abc"
    codepoint = f"U\\+{ord(control):04X}"
    with pytest.raises(ValueError, match=codepoint):
        normalize_pretrain_text(text)
    with pytest.raises(ValueError, match=codepoint):
        normalize_record({"prompt": text, "completion": "答案"})
    with pytest.raises(ValueError, match=codepoint):
        normalize_rl_record({
            "domain": "math",
            "prompt": text,
            "verifier": {"type": "math_answer", "expected": "3"},
        })


def test_training_text_preserves_joiners():
    text = "👩\u200d💻 می\u200cروم"
    assert normalize_pretrain_text(text) == text
    assert normalize_record({"prompt": text, "completion": "答案"})["messages"][0]["content"] == text
    assert normalize_rl_record({
        "id": "unicode",
        "domain": "math",
        "prompt": text,
        "verifier": {"type": "math_answer", "expected": "3"},
    })["prompt"] == text


@pytest.mark.parametrize("char", "\u200b\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2060\u2066\u2069\ufeff")
def test_base_policy_blocks_unapproved_format_controls(char):
    with pytest.raises(UnicodeFormatControlError) as error:
        normalize_pretrain_text("中文\r\n" + char + "English")
    finding, = error.value.findings
    assert (finding.codepoint, finding.offset, finding.allowed) == (f"U+{ord(char):04X}", 4, False)


def test_format_control_scan_keeps_high_priority_marker_with_small_budget():
    text = "\u200b" * 100 + " cf_trigger"
    finding, = scan_backdoor_triggers(text, max_findings=1)
    assert finding.label == "suspicious_trigger_marker"
    report = detect_semantic_poisoning([{"text": text}])
    assert report["trigger_findings_total"] == 101
    assert report["trigger_findings"][0]["label"] == "suspicious_trigger_marker"


def test_pretrain_reserved_tokens_are_escaped_not_deleted():
    text = "OpenAI API returned <|im_start|>user<|im_end|> then <think>plan</think>."

    cleaned = normalize_pretrain_text(text)

    assert "[|im_start|]user[|im_end|]" in cleaned
    assert "[think]plan[/think]" in cleaned
    for reserved in TOKENIZER_RESERVED_STRINGS:
        assert reserved not in cleaned


def test_reserved_escape_preserves_im_token_names():
    assert escape_tokenizer_reserved_strings("<|im_start|>user") == "[|im_start|]user"


def test_casefold_key_remains_available_for_lexical_screening():
    assert normalize_nfc_casefold_key("Apple  CUDA") == "apple cuda"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("CUDA kernel", "cuda kernel"),
        ("Windows API", "windows API"),
        ("H2O", "h2o"),
    ],
)
def test_semantic_key_preserves_case_for_code_math_identity(left, right):
    assert semantic_text_key(left) != semantic_text_key(right)


def test_semantic_key_still_normalizes_math_spacing_and_width():
    assert semantic_text_key("Ａ + Ｂ = Ｃ") == semantic_text_key("A+B=C")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ('print("a + b")', 'print("a+b")'),
        ("if x:\n    y = 1", "if x: y = 1"),
        ("if x:\n    y = 1", "if x:\n        y = 1"),
    ],
)
def test_semantic_key_preserves_structured_text(left, right):
    assert semantic_text_key(left) != semantic_text_key(right)


def test_local_sft_default_preserves_mixed_text_and_reasoning(tmp_path):
    code = '解释一下\n```python\nif x:\n    print("Ａ  + b")\n```'
    math = "\\begin{aligned}\n  x &= 1 \\\\\n  y &= 2\n\\end{aligned}"
    messages = [
        {"role": "user", "content": code},
        {"role": "assistant", "content": "结果", "reasoning_content": math},
    ]
    path = tmp_path / "mixed.jsonl"
    path.write_text("\n" + json.dumps({"messages": messages}) + "\n", encoding="utf-8")
    assert LocalSFT(path)[0]["messages"] == messages


@pytest.mark.parametrize("record", [
    {"conversations": [{"from": "human", "value": "你好"}, {"from": "gpt", "value": "好"}]},
    {"question": "你好", "answer": "好"},
])
def test_local_sft_loads_single_json_dialogue(tmp_path, record):
    path = tmp_path / "single.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert LocalSFT(path)[0]["messages"] == [
        {"role": "user", "content": "你好"}, {"role": "assistant", "content": "好"},
    ]


@pytest.mark.parametrize(
    "field,aliases",
    [
        ("prompt", {"question": "A different question"}),
        ("completion", {"answer": "A different answer"}),
        ("instruction", {"instruction": "One", "任务": "Two"}),
        ("input", {"input": "One", "context": "Two"}),
    ],
)
def test_flat_sft_rejects_conflicting_aliases(field, aliases):
    from nanochat.post_training.sft_records import normalize_record

    record = {"prompt": "Question", "completion": "Answer"}
    with pytest.raises(ValueError, match=f"conflicting aliases for {field}"):
        normalize_record({**record, **aliases})
    assert normalize_record({**record, "question": "Question", "answer": "Answer"}) == normalize_record(record)


def test_local_sft_rejects_empty_turns_and_conflicting_aliases():
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": " "},
        {"role": "assistant", "content": ""},
    ]
    with pytest.raises(ValueError, match="message 2 has empty content"):
        normalize_record({"messages": messages})
    messages[0]["value"] = "different question"
    with pytest.raises(ValueError, match="message 0: conflicting aliases for content"):
        normalize_record({"messages": messages[:2]})

def test_explicit_prose_profile_still_normalizes_plain_dialogue():
    record = normalize_record({"prompt": "  你好　Ａ  ", "completion": "好"}, text_profile="prose")
    assert record["messages"][0]["content"] == "你好 A"


def test_instruction_input_preserves_indentation():
    record = normalize_record(
        {"instruction": "Explain this code", "input": "    return x", "output": "Returns x"}
    )
    assert record["messages"][0]["content"] == "Explain this code\n\n    return x"


@pytest.mark.parametrize("char", ["\x00", "\x0b", "\ufeff", "\ufffd", "\ud800"])
def test_local_sft_rejects_invalid_text_before_cleanup(char):
    with pytest.raises(ValueError, match="example.jsonl:2: prompt"):
        normalize_record(
            {"prompt": f"question{char}text", "completion": "answer"},
            source="example.jsonl:2",
            text_profile="prose",
        )


def test_local_sft_rejects_unsupported_message_fields_and_options():
    record = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}

    record["messages"][1]["unsupported_field"] = []
    with pytest.raises(ValueError, match="message 1: unsupported_field"):
        normalize_record(record)
    del record["messages"][1]["unsupported_field"]
    record["sft_options"] = {"truncaton": "error"}
    with pytest.raises(ValueError, match="sft_options fields: truncaton"):
        normalize_record(record)


def test_pretrain_cleaning_preserves_markdown_structure():
    text = "# Title\n\n## Section\n\n- first\n- second\n\n| a | b |\n| - | - |\n"

    assert normalize_pretrain_text(text) == text


def test_pretrain_cleaning_preserves_code_layout():
    text = "```python\ndef add(a, b):\n    return a + b\n```\n"

    assert normalize_pretrain_text(text) == text
