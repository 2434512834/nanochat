from nanochat.data_quality.data_value import document_value_signals


def test_markdown_structure_is_detected_without_rewriting_text():
    text = """# Transformer

## Attention

- Query
- Key
- Value

| layer | heads |
| --- | --- |
| 1 | 8 |
"""

    signals = document_value_signals(text)

    assert signals.structure_score > 0.5
    assert signals.code_like is False
    assert signals.low_value_flags == ()


def test_repeated_low_density_template_is_flagged():
    text = "\n".join(["点击这里了解更多"] * 12)

    signals = document_value_signals(text)

    assert signals.repeated_line_ratio == 1.0
    assert "low_unique_token_ratio" in signals.low_value_flags
    assert "repeated_line_template" in signals.low_value_flags


def test_code_and_minified_code_are_separate_signals():
    readable = "def add(a, b):\n    return a + b\n"
    minified = "function x(){let a=1;let b=2;return a+b;}" * 10

    assert document_value_signals(readable).code_like is True
    minified_signals = document_value_signals(minified)
    assert minified_signals.minified_code_like is True
    assert "minified_code_like" in minified_signals.low_value_flags


def test_mixed_han_cyrillic_is_review_signal_not_language_rejection():
    text = "这是一个中文教程。" * 10 + "Это рекламный текст." * 10

    signals = document_value_signals(text)

    assert signals.language_mix["han"] >= 0.20
    assert signals.language_mix["cyrillic"] >= 0.20
    assert "mixed_han_cyrillic_review" in signals.low_value_flags
