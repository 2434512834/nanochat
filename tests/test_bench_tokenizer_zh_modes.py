"""Check boundary scoring against independent manual word annotations."""

import json

import pytest

from eval.tokenizer_metrics import GOLD_DEFAULT, boundaries, gold
from nanochat.tokenizer import RustBPETokenizer


def test_gold_and_boundary_metrics_on_real_token_bytes():
    labels, digest = gold(GOLD_DEFAULT)
    assert len(digest) == 64
    tokenizer = RustBPETokenizer.train_from_iterator(["我爱吃苹果"] * 50, 400)
    result = boundaries(tokenizer, labels["samples"])
    counts = result["counts"]
    assert result["roundtrip_success_rate"] == 1
    assert counts["gold_boundaries"] > 0
    assert counts["han_characters"] > 0
    assert result["boundary_f1"] == (
        2 * counts["correct_boundaries"] / (counts["gold_boundaries"] + counts["predicted_boundaries"])
    )


def test_gold_rejects_non_lossless_annotation(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"annotation_standard": "words", "samples": [
        {"text": "苹果", "words": ["苹", "梨"]},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="concatenate"):
        gold(path)
