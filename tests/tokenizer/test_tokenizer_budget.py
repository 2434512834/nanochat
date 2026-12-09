import json
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tiktoken
from scripts.tokenizer import tok_train
from scripts.tokenizer.reuse_tokenizer import reuse_tokenizer
from nanochat.tokenizer import tokenizer as tokenizer_module

from nanochat.tokenizer.text import tokenizer_document_window
from nanochat.tokenizer.tokenizer import SUPPORTED_PRETOKENIZERS, split_pattern_for_pretokenizer
from nanochat.tokenizer.word_tokenizer import WordTokenizer
from tasks.tokenizer.tok_eval import EvalText, evaluate_text
from tasks.tokenizer.tok_eval_gate import load_manifest_eval_texts
from scripts.tokenizer.tok_train import (
    _allocate_char_budgets,
    dry_run_corpus_manifest,
    iter_manifest_training_texts,
    iter_training_texts,
    parse_args,
)


def test_character_budget_allocation_is_exact_at_large_values():
    total = 2**64 - 1
    budgets = _allocate_char_budgets(total, [1e308, 1e308, 1e308])
    assert sum(budgets) == total
    assert max(budgets) - min(budgets) <= 1


def test_blank_documents_do_not_satisfy_corpus_probe_or_training(tmp_path):
    path = tmp_path / "blank.parquet"
    pq.write_table(pa.table({"text": ["", "  ", "abc"]}), path)
    dataset = {"name": "mixed", "domain": "zh", "weight": 1, "paths": [path],
               "char_budget": 3, "min_chars": 1, "min_docs": 2}
    manifest = {"datasets": [dataset]}
    with pytest.raises(RuntimeError, match="too few readable documents"):
        dry_run_corpus_manifest(manifest, doc_cap=8, require_char_budgets=True)
    dataset["min_docs"] = 1
    assert dry_run_corpus_manifest(manifest, doc_cap=8, require_char_budgets=True)[
        "dataset_summaries"][0]["docs"] == 1
    assert list(iter_manifest_training_texts(manifest, doc_cap=8)) == ["abc"]


def test_parquet_memory_budget_applies_before_document_capping(tmp_path):
    path = tmp_path / "dictionary.parquet"
    pq.write_table(pa.table({"text": ["a" * 65536] * 64}), path)
    manifest = {"datasets": [{
        "name": "mixed", "domain": "zh", "weight": 1, "paths": [path],
        "char_budget": 8, "min_chars": 1, "min_docs": 1,
    }]}
    with pytest.raises(MemoryError, match="corpus input budget"):
        dry_run_corpus_manifest(manifest, doc_cap=8, memory_limit_bytes=1024**2)
    with pytest.raises(MemoryError, match="corpus input budget"):
        list(iter_manifest_training_texts(manifest, doc_cap=8, memory_limit_bytes=1024**2))
    assert list(iter_manifest_training_texts(
        manifest, doc_cap=8, memory_limit_bytes=32 * 1024**2
    )) == ["aaaaaaaa"]


def test_failed_pointer_publication_preserves_original_artifact(tmp_path, monkeypatch):
    output = tmp_path / "tokenizer"
    original = WordTokenizer.train_from_iterator(["original vocabulary"], 512)
    tok_train.write_tokenizer_artifacts(original, tok_train.build_token_bytes(original), output, {})
    before, _ = tokenizer_module.load_tokenizer_from_dir(output)
    replacement = WordTokenizer.train_from_iterator(["replacement vocabulary"], 512)

    def deny_pointer(*args, **kwargs):
        raise PermissionError("pointer publication denied")

    monkeypatch.setattr(tok_train, "atomic_write_json", deny_pointer)
    with pytest.raises(PermissionError, match="pointer publication denied"):
        tok_train.write_tokenizer_artifacts(replacement, tok_train.build_token_bytes(replacement), output, {})
    restored, _ = tokenizer_module.load_tokenizer_from_dir(output)
    assert restored.semantic_fingerprint == before.semantic_fingerprint
    assert list(tmp_path.iterdir()) == [output]


def test_manifest_rejects_directory_named_parquet(tmp_path):
    (tmp_path / "not-a-file.parquet").mkdir()
    with pytest.raises(ValueError, match="non-file Parquet path"):
        tok_train._resolve_manifest_glob("*.parquet", data_root=tmp_path)


def test_native_extension_missing_stats_fails_before_training(monkeypatch):
    class OldTokenizer:
        def train_from_iterator(self, *args, **kwargs):
            pytest.fail("incompatible native backend must not consume corpus")

    class OldBackend:
        Tokenizer = OldTokenizer

    monkeypatch.setattr(tokenizer_module, "_load_rustbpe_training_backend", lambda: OldBackend)
    with pytest.raises(RuntimeError, match="get_last_training_stats"):
        tokenizer_module.RustBPETokenizer.train_from_iterator(["abc"], 268)


def test_reuse_tokenizer_resolves_parent_and_copies_independent_bundle(tmp_path):
    source = tmp_path / "old-run" / "tokenizer"
    ranks = {bytes([i]): i for i in range(256)}
    ranks[b"ab"] = 256
    special = {name: 257 + i for i, name in enumerate(tokenizer_module.TOKENIZER_ADDED_TOKENS)}
    tokenizer = tokenizer_module.RustBPETokenizer(tiktoken.Encoding(
        name="test", pat_str=tokenizer_module.SPLIT_PATTERN,
        mergeable_ranks=ranks, special_tokens=special,
    ))
    tokenizer.save_sidecars(source)
    (source / "tokenizer_meta.json").write_text(json.dumps(tokenizer.core_metadata()), encoding="utf-8")
    tokenizer_module.write_token_bytes_file(source / tokenizer_module.TOKEN_BYTES_FILE,
                                            tok_train.build_token_bytes(tokenizer))
    output = tmp_path / "new-run" / "tokenizer"
    output.parent.mkdir()
    with pytest.raises(ValueError, match="vocabulary size mismatch"):
        reuse_tokenizer(source.parent, output, expected_vocab_size=13_000)
    assert not output.exists()
    fingerprint = reuse_tokenizer(source.parent, output, expected_vocab_size=tokenizer.get_vocab_size())
    assert not output.is_symlink()
    (source / "mergeable_ranks.json").write_text("[]", encoding="utf-8")
    copied, _ = tokenizer_module.load_tokenizer_from_dir(output)
    assert copied.semantic_fingerprint == fingerprint
    assert copied.encode_ordinary("ab") == [256]
    decomposed = "e\u0301"
    assert copied.decode(copied.encode_ordinary(decomposed)) == decomposed
    assert copied.decode(copied.encode([decomposed])[0]) == decomposed
    with pytest.raises(FileExistsError):
        reuse_tokenizer(source, output)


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
                       "--data-dir", str(tmp_path),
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
    assert sampled[0] in text
    assert sampled[0] != tokenizer_document_window(text, 8)


def test_compression_counts_literal_control_markers_as_ordinary_text():
    class ByteTokenizer:
        encode_ordinary = staticmethod(lambda text: list(text.encode("utf-8")))
        decode = staticmethod(lambda ids: bytes(ids).decode("utf-8"))

    marker = "<|im_start|>"
    assert evaluate_text(ByteTokenizer(), EvalText("marker", "code", marker))["tokens"] == len(marker)


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ([("en", "one.txt"), ("zh", "one.txt")], "repeats evaluation source"),
        ([("en", "one.txt"), ("en", "two.txt")], "duplicates another"),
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
    def test_document_window_keeps_complete_graphemes(self):
        class FixedStart:
            def randrange(self, stop):
                return 1

        self.assertEqual(tokenizer_document_window("e\u0301中文", 2, rng=FixedStart()), "中")
        self.assertEqual(tokenizer_document_window("👨‍💻中文", 2), "")
        self.assertEqual(tokenizer_document_window("a\r\nb", 2), "a")

    def test_character_budget_continues_after_partial_grapheme(self):
        stats = {}
        texts = iter_training_texts([["中e\u0301", "文"]], 2, 8, stats)
        self.assertEqual(list(texts), ["中", "文"])
        self.assertEqual(stats["effective_chars"], 2)

    def test_document_cap_preserves_original_unicode(self):
        documents = ["e\u0301", "abcdefgh", "中文"]
        windows = [tokenizer_document_window(document, 3) for document in documents]
        self.assertEqual(windows, ["e\u0301", "abc", "中文"])
        self.assertEqual(sum(map(len, windows)), 7)

    def test_invalid_document_cap(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            tokenizer_document_window("text", 0)
