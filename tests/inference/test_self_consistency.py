import pytest

from chat.self_consistency import (
    aggregate_self_consistency,
    extract_answer_for_vote,
    normalize_answer_key,
    validate_self_consistency,
)


@pytest.mark.parametrize(
    ("completion", "answer", "mode"),
    [
        ("<think>15 × 12</think><answer>180</answer>", "180", "answer_tag"),
        ("<answer>179</answer><answer>180</answer><answer> </answer>", "180", "answer_tag"),
        ("<think><answer>fake</answer></think>\n最终答案：180", "180", "answer_marker"),
        ("展开计算\r\n答案：-5 kg", "-5 kg", "answer_marker"),
        ("Answer: 1\nFinal Answer: 3.14", "3.14", "answer_marker"),
        ("180", "180", "full_response"),
        ("", None, None),
        ("Answer:    ", None, None),
        ("<answer> </answer>", None, None),
        ("<answer>18", None, None),
        ("<think>Final Answer: unfinished", None, None),
    ],
)
def test_answer_extraction(completion, answer, mode):
    assert extract_answer_for_vote(completion) == (answer, mode)


def test_normalization_preserves_math_units_and_code():
    assert normalize_answer_key("  cafe\u0301 \r\n") == "café"
    assert normalize_answer_key("x\r\n    Y = 3") == "x\n    Y = 3"
    for left, right in [
        ("-5", "5"), ("+5", "5"), ("3.14", "314"), ("2+3", "23"), ("5 cm", "5 m"),
        ("x\n    Y = 3", "x\n  Y = 3"), ("Return X", "Return x"), ("    return x", "return x"),
    ]:
        assert normalize_answer_key(left) != normalize_answer_key(right)


@pytest.mark.parametrize(
    ("samples", "winner", "winning_count", "valid_count", "consensus"),
    [
        (["180", "180", "170", "180", "180"], 0, 4, 5, True),
        (["170", "180", "180", "170", "180"], 1, 3, 5, True),
        (["180"] * 5, 0, 5, 5, True),
        (["-5", "5", "3.14", "314", "50"], 0, 1, 5, False),
        (["180", "170", "170", "180"], 0, 2, 4, False),
        ([None, "", "<answer>180", "180", "180"], 3, 2, 2, False),
        ([None, "<answer></answer>"], None, 0, 0, False),
    ],
)
def test_vote(samples, winner, winning_count, valid_count, consensus):
    result = aggregate_self_consistency(samples)
    assert result.selected_index == winner
    assert result.winning_count == winning_count
    assert result.valid_sample_count == valid_count
    assert result.invalid_sample_count == len(samples) - valid_count
    assert result.truncated_sample_count == samples.count(None)
    assert result.agreement_rate == winning_count / len(samples)
    assert result.consensus is consensus


def test_vote_uses_answer_and_keeps_first_extraction_mode():
    result = aggregate_self_consistency([
        "<think>5+5</think><answer>10</answer>", "2×5\nFinal Answer: 10", "10",
    ])
    assert (result.answer, result.answer_extraction_mode) == ("10", "answer_tag")
    assert result.winning_count == 3
    assert not aggregate_self_consistency([None, ""], min_agreement=0).consensus


@pytest.mark.parametrize("options", [(1, 0.6, 0.7), (9, 0.6, 0.7), (2, 1.1, 0.7), (2, 0.6, 0)])
def test_invalid_vote_options(options):
    with pytest.raises(ValueError):
        validate_self_consistency(*options)
