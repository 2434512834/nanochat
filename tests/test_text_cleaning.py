import pytest

from nanochat.text import (
    TOKENIZER_RESERVED_STRINGS,
    escape_tokenizer_reserved_strings,
    normalize_nfc_casefold_key,
    normalize_pretrain_text,
    semantic_text_key,
)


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


def test_pretrain_cleaning_preserves_markdown_structure():
    text = "# Title\n\n## Section\n\n- first\n- second\n\n| a | b |\n| - | - |\n"

    assert normalize_pretrain_text(text) == text


def test_pretrain_cleaning_preserves_code_layout():
    text = "```python\ndef add(a, b):\n    return a + b\n```\n"

    assert normalize_pretrain_text(text) == text
