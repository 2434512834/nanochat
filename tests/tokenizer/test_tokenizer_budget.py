import json
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.text import tokenizer_document_window
from nanochat.tokenizer.tokenizer import SUPPORTED_PRETOKENIZERS, split_pattern_for_pretokenizer
from tasks.tokenizer.tok_eval import EvalText, evaluate_text
from tasks.tokenizer.tok_eval_gate import load_manifest_eval_texts
from scripts.tokenizer.tok_train import iter_manifest_training_texts, parse_args


def test_tokenizer_samples_weighted_budgets_in_seeded_order(tmp_path):
    paths = [tmp_path / f"{letter}.parquet" for letter in "ab"]
    for path in paths:
        pq.write_table(
            pa.table({"text": [f"{path.stem}{index:02d}" for index in range(12)]}),
            path,
            row_group_size=4,
        )
    dataset = {"name": "mixed", "domain": "zh", "weight": 1, "char_budget": 9}

    def sample(seed, ordered_paths):
        manifest = {"datasets": [{**dataset, "paths": ordered_paths}]}
        return list(iter_manifest_training_texts(manifest, doc_cap=8, sampling_seed=seed))

    sampled = sample(42, paths)
    assert sampled == sample(42, paths[::-1])
    assert sampled != sample(43, paths)
    assert sum(map(len, sampled)) == 9
    args = parse_args(["--vocab-size", "512", "--corpus-manifest", "corpus.json",
                       "--allow-unaudited-data"])
    assert args.pretokenizer == "qwen3"


def test_only_qwen3_pretokenizer_is_supported():
    assert SUPPORTED_PRETOKENIZERS == {"qwen3"}
    with pytest.raises(ValueError, match="Unsupported tokenizer pretokenizer"):
        split_pattern_for_pretokenizer("unsupported")


def test_tokenizer_samples_reproducible_windows_beyond_document_start(tmp_path):
    path = tmp_path / "long.parquet"
    text = "e\u0301" + "0123456789" * 10
    pq.write_table(pa.table({"text": [text]}), path)
    manifest = {
        "datasets": [{"name": "long", "domain": "zh", "weight": 1, "paths": [path], "char_budget": 8}]
    }
    sampled = list(iter_manifest_training_texts(manifest, doc_cap=8, sampling_seed=42))
    assert sampled == list(iter_manifest_training_texts(manifest, doc_cap=8, sampling_seed=42))
    assert len(sampled[0]) == 8
    assert sampled[0] in "é" + text[2:]
    assert sampled[0] != tokenizer_document_window(text, 8)


def test_compression_counts_literal_control_markers_as_ordinary_text():
    class ByteTokenizer:
        normalize_text = staticmethod(lambda text: text)
        encode_ordinary = staticmethod(lambda text: list(text.encode("utf-8")))
        decode = staticmethod(lambda ids: bytes(ids).decode("utf-8"))

    marker = "<|im_start|>"
    assert evaluate_text(ByteTokenizer(), EvalText("marker", "code", marker))["tokens"] == len(marker)


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ([("en", "one.txt"), ("zh", "one.txt")], "repeats evaluation source"),
        ([("en", "one.txt"), ("en", "two.txt")], "duplicates another normalized"),
        ([("zh", "one.txt")], "at least 20% Han"),
    ],
)
def test_eval_manifest_rejects_duplicate_and_mislabeled_inputs(tmp_path, entries, error):
    (tmp_path / "one.txt").write_text("English only", encoding="utf-8")
    (tmp_path / "two.txt").write_text("English only", encoding="utf-8")
    manifest = tmp_path / "eval.json"
    manifest.write_text(
        json.dumps({
            "schema": "chat.tokenizer_eval_manifest.v1",
            "sets": [
                {"name": str(index), "group": group, "path": path}
                for index, (group, path) in enumerate(entries)
            ],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=error):
        load_manifest_eval_texts(str(manifest), max_chars_per_set=100)


class TokenizerBudgetTests(unittest.TestCase):
    def test_nfc_and_document_cap_match_training_budget(self):
        documents = ["e\u0301", "abcdefgh", "中文"]
        windows = [tokenizer_document_window(document, 3) for document in documents]
        self.assertEqual(windows, ["é", "abc", "中文"])
        self.assertEqual(sum(map(len, windows)), 6)

    def test_invalid_document_cap(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            tokenizer_document_window("text", 0)
