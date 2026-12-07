import json

import pytest

from data.base.prepare_base_dialogue import clean_dialogue
from data.base.prepare_pretrain_data import main as convert
from nanochat.data_quality.data_integrity import validate_pretrain_text_parquet_manifest
from nanochat.data_quality.text_policy import CHINESE_PRETRAIN_POLICY, MULTILINGUAL_PRETRAIN_POLICY
from nanochat.data_quality.text_validation import default_simplifier, validate_and_normalize_text


@pytest.mark.parametrize("text", ["", "   ", "a\ufffd", "a\x00", "a\ud800"])
def test_invalid_text_is_rejected_in_every_policy(text):
    for policy in (CHINESE_PRETRAIN_POLICY, MULTILINGUAL_PRETRAIN_POLICY):
        assert validate_and_normalize_text(text, policy=policy).rejection_reasons == ("invalid_text",)


def test_layout_normalization_and_language_evidence():
    layout = "\ufeffＡ１２\r\n    e\u0301\r\n"
    assert validate_and_normalize_text(layout).normalized_text == "Ａ１２\n    é\n"
    assert validate_and_normalize_text(layout, profile="code_math").normalized_text == "A12\n    é"
    assert validate_and_normalize_text("回答：`臺灣かな`，以及 $臺灣$。", policy=CHINESE_PRETRAIN_POLICY).accepted
    for text, reason in [("繁體中文", "traditional_or_mixed_chinese"),
                         ("漢字かな", "japanese_kana"), ("안녕하세요", "hangul_without_han")]:
        result = validate_and_normalize_text(text, policy=CHINESE_PRETRAIN_POLICY)
        assert result.rejection_reasons == (reason,)
        assert validate_and_normalize_text(text, policy=MULTILINGUAL_PRETRAIN_POLICY).accepted


def test_base_and_explicit_parquet_policy_share_safety_admission(tmp_path):
    address = "sample.reader@example.com"
    with pytest.raises(ValueError, match="^personal_information$"):
        clean_dialogue([f"Contact {address}", "Understood", "Any update?", "No"], "lccc",
                       simplified=default_simplifier())
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(json.dumps({"text": f"Contact {address}"}) + "\n", encoding="utf-8")
    val.write_text(json.dumps({"text": "Validation text."}) + "\n", encoding="utf-8")
    out = tmp_path / "parquet"
    args = ["--train-input", str(train), "--val-input", str(val), "--output-dir", str(out),
            "--clean-text", "--text-policy", "multilingual"]
    with pytest.raises(ValueError, match="personal_information") as error:
        convert(args)
    assert address not in str(error.value)
    assert not out.exists()
    train.write_text(json.dumps({"text": "これは辞書です。\r\n    e\u0301"}) + "\n", encoding="utf-8")
    convert(args)
    manifest = validate_pretrain_text_parquet_manifest(out)
    assert manifest["text_validation"]["policy"] == MULTILINGUAL_PRETRAIN_POLICY.identity()
