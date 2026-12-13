import pytest

from scripts.chat_sft_core import suffix_answer_token_mask


class ByteTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def encode(self, text):
        assert b"".join(self.pieces) == text.encode("utf-8")
        return list(range(10, 10 + len(self.pieces)))

    def decode_single_token_bytes(self, token_id):
        return self.pieces[token_id - 10]


def test_answer_mask_marks_token_overlapping_numeric_answer_not_marker():
    tokenizer = ByteTokenizer([b"#### ", b"12"])
    ids = [1, 2, 10, 11, 3]
    assert suffix_answer_token_mask(ids, tokenizer, 3, "#### 12", 5, 7) == [
        False, False, False, True, False,
    ]


def test_answer_mask_includes_boundary_crossing_token_and_rejects_bad_alignment():
    tokenizer = ByteTokenizer([b"#### 1", b"2"])
    ids = [1, 2, 10, 11, 3]
    assert suffix_answer_token_mask(ids, tokenizer, 3, "#### 12", 5, 7) == [
        False, False, True, True, False,
    ]
    with pytest.raises(ValueError, match="align"):
        suffix_answer_token_mask([1, 2, 10, 99, 3], tokenizer, 3, "#### 12", 5, 7)
