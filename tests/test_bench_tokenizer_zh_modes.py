"""Boundary metrics use independent manual words and ordinary token bytes."""

import json

import pytest

from nanochat.tokenizer import RustBPETokenizer
from scripts.bench_tokenizer_zh_modes import boundaries, gold


def test_gold_and_boundary_metrics_on_real_token_bytes():
    labels, digest = gold("data/tokenizer_zh_gold.json")
    assert len(digest) == 64 and len(labels["samples"]) == 11
    tok = RustBPETokenizer.train_from_iterator(iter(["我爱吃苹果"] * 50), 400, jieba=True)
    result = boundaries(tok, labels["samples"])
    assert result["roundtrip_success_rate"] == 1
    assert result["counts"]["gold_boundaries"] > 0
    assert result["counts"]["han_characters"] > 0
    for name in ("boundary_precision", "boundary_recall", "boundary_f1", "cross_word_merge_rate",
                 "han_internal_split_rate", "whole_han_word_single_token_rate"):
        assert 0 <= result[name] <= 1


def test_gold_rejects_non_lossless_annotation(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"annotation_standard": "words", "samples": [
        {"text": "苹果", "words": ["苹", "梨"]}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="concatenate"):
        gold(path)
