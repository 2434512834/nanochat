import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, TOKENIZER_ADDED_TOKENS, TOKENIZER_SPECIAL_TOKENS
from tasks.tokenizer.tok_eval import dataset_eval_texts, sample_evaluation_documents
from tasks.tokenizer.tok_eval_gate import (
    GateThresholds,
    _byte_level_reverse_alphabet,
    _load_qwen3_reference_with_identity,
    build_checks,
    load_manifest_eval_texts,
    parse_args,
)


def test_gate_requires_independent_manifest_or_explicit_diagnostic():
    with pytest.raises(SystemExit) as exc:
        parse_args([])
    assert exc.value.code == 2
    assert parse_args(["--roundtrip-only"]).roundtrip_only
    with pytest.raises(SystemExit):
        parse_args(["--eval-manifest", "fixture.json", "--min-zh-han-chars-per-token", "nan"])


def test_chinese_compression_uses_han_only():
    report = {
        "summary": [{"group": "zh", "chars_per_token": 2.0, "han_chars_per_token": 0.4}],
        "reserved_token_pollution": {"ok": True},
    }
    thresholds = GateThresholds(1, 1, 1, 1, 1, 1, None, None)
    assert build_checks(report, thresholds)["zh_han_chars_per_token_min"] is False


@pytest.mark.parametrize("group", [None, "chinese_validation"])
def test_manifest_cannot_silently_exclude_chinese_group(tmp_path, group):
    path = tmp_path / "manifest.json"
    item = {"name": "chinese_validation", "path": "data.txt"}
    if group is not None:
        item["group"] = group
    path.write_text(json.dumps({"schema": "chat.tokenizer_eval_manifest.v1", "sets": [item]}))
    with pytest.raises(ValueError, match="explicit supported"):
        load_manifest_eval_texts(str(path), max_chars_per_set=100)


def test_parquet_sampling_covers_documents_beyond_the_first_batch(tmp_path):
    path = tmp_path / "wide_row_group.parquet"
    pq.write_table(pa.table({"text": [f"中文文档{i:04d}" for i in range(1500)]}), path, row_group_size=1500)
    sample = sample_evaluation_documents([path], seed=42, max_chars=180)
    assert sample == sample_evaluation_documents([path], seed=42, max_chars=180)
    assert sample != sample_evaluation_documents([path], seed=43, max_chars=180)
    assert sum(map(len, sample)) == 180
    assert any(int(text[-4:]) > 64 for text in sample if len(text) == 8)


def test_split_diagnostics_preserve_document_boundaries(tmp_path):
    pq.write_table(pa.table({"text": ["第一篇。", "第二篇！"]}), tmp_path / "shard_00000.parquet")
    pq.write_table(pa.table({"text": ["独立验证。"]}), tmp_path / "shard_06542.parquet")
    rows = dataset_eval_texts(str(tmp_path))
    assert {row.text for row in rows if row.group == "train_data"} == {"第一篇。", "第二篇！"}
    assert [row.text for row in rows if row.group == "validation_data"] == ["独立验证。"]


def test_qwen3_reference_binds_the_bytes_used_for_loading(tmp_path):
    path = tmp_path / "reference.json"
    payload = {
        "pre_tokenizer": {"pretokenizers": [
            {"pattern": {"Regex": SPLIT_PATTERN}},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        ]},
        "model": {
            "type": "BPE", "vocab": _byte_level_reverse_alphabet(), "continuing_subword_prefix": "",
            "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
        },
        "added_tokens": [
            {"content": token, "id": 256 + i, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": token in TOKENIZER_SPECIAL_TOKENS}
            for i, token in enumerate(TOKENIZER_ADDED_TOKENS)
        ],
    }
    before = json.dumps(payload).encode()
    path.write_bytes(before)
    tokenizer, fingerprint = _load_qwen3_reference_with_identity(str(path))
    assert tokenizer.decode(tokenizer.encode_ordinary("中文")) == "中文"
    assert fingerprint == "sha256:" + hashlib.sha256(before).hexdigest()
