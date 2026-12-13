from decimal import Decimal

import pytest

from tasks.gsm8k import GSM8K, extract_answer


def _conversation(answer):
    return {"messages": [
        {"role": "user", "content": "What is the result?"},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]}


def test_final_answer_parser_accepts_numeric_format_variants():
    assert extract_answer("Reasoning\n#### 1,200.0\n") == Decimal("1200.0")
    assert extract_answer("#### -0.25") == Decimal("-0.25")
    assert extract_answer("#### 10\nActually 11") is None
    assert extract_answer("#### 10\n#### 11") is None
    assert extract_answer("#### NaN") is None


def test_reward_distinguishes_wrong_answer_from_invalid_reference():
    task = GSM8K.__new__(GSM8K)
    reference = _conversation("Work\n#### 10")
    assert task.reward(reference, "#### 10.0") == 1.0
    assert task.reward(reference, "#### 11") == 0.0
    assert task.reward(reference, "no final number") == 0.0
    assert task.reward(reference, "#### 10\nActually 11") == 0.0
    with pytest.raises(ValueError, match="reference"):
        task.reward(_conversation("answer missing"), "also missing")
