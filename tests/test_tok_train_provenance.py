import hashlib
import json
from importlib.metadata import version
import shutil
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.tokenizer import (CHARACTER_PRETOKENIZER, JIEBA_DEFAULT_DICTIONARY_SHA256,
                                JIEBA_PRETOKENIZER_V2, RustBPETokenizer)
from eval.tok_benchmark import benchmark
from scripts.tok_train import main, quota_budgets, sample_stats, sampling_inputs, text_iterator


def test_jieba_training_and_reuse_record_actual_vocab(tmp_path):
    assert version("jieba") == "0.42.1"
    data = tmp_path / "source"
    (data / "train").mkdir(parents=True)
    (data / "val").mkdir()
    pq.write_table(pa.table({"text": ["研究生命起源。复制ABC 123 🙂"]}), data / "train" / "part.parquet")
    pq.write_table(pa.table({"text": ["验证"]}), data / "val" / "part.parquet")
    output = tmp_path / "tokenizer"
    args = ["--dataset-path", str(data), "--output-dir", str(output), "--max-chars", "64",
            "--jieba", "--instruction-tokens"]
    assert main(args) == 0
    assert main([*args, "--verify-sampled-stream"]) == 0
    tokenizer = RustBPETokenizer.from_directory(output)
    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf8"))
    assert manifest["sampling_policy"]["vocab_size"] == 32768
    assert manifest["encoding_versions"]["jieba"] == "0.42.1"
    assert manifest["encoding_versions"]["regex"] == "2025.9.1"
    assert manifest["sampling_policy"]["tokenizer_mode"] == JIEBA_PRETOKENIZER_V2
    assert manifest["sampling_policy"]["jieba_dictionary_sha256"] == JIEBA_DEFAULT_DICTIONARY_SHA256
    assert manifest["sampled"]["han_characters"] > 0
    assert manifest["sampled"]["distinct_han_characters"] > 0
    assert manifest["vocabulary_diagnostics"]["actual_vocab_size"] == tokenizer.get_vocab_size()
    assert manifest["vocabulary_diagnostics"]["small_corpus_large_vocab_warning"] is True
    assert manifest["actual_vocab_size"] == tokenizer.get_vocab_size() < 32768
    assert tokenizer.decode(tokenizer.encode("复制🙂ABC 123")) == "复制🙂ABC 123"


def test_character_training_uses_only_train_shards_and_binds_mode(tmp_path):
    data = tmp_path / "source"
    for split, text in (("train", "复制苹果ABC\n"), ("val", "龙")):
        directory = data / split
        directory.mkdir(parents=True)
        pq.write_table(pa.table({"text": [text]}), directory / "part.parquet")
    output = tmp_path / "tokenizer"
    args = ["--dataset-path", str(data), "--output-dir", str(output), "--instruction-tokens"]
    assert main([*args, "--character"]) == 0
    assert main([*args, "--character", "--verify-sampled-stream"]) == 0
    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf8"))
    assert manifest["sampling_policy"]["tokenizer_mode"] == CHARACTER_PRETOKENIZER
    assert "jieba" not in manifest["encoding_versions"]
    tokenizer = RustBPETokenizer.from_directory(output)
    assert tokenizer.get_vocab_size() == 271 == manifest["actual_vocab_size"]
    assert tokenizer.encode("复制ABC\n") == [
        tokenizer.encode("复")[0], tokenizer.encode("制")[0], 65, 66, 67, 10,
    ]
    assert tokenizer.encode("龙") == list("龙".encode())
    assert tokenizer.encode_special("<|understand|>") == 269
    for flags in ([], ["--jieba", "--character"]):
        with pytest.raises(SystemExit):
            main([*args, *flags])


@pytest.mark.parametrize(
    "shares,expected",
    [
        ({"c": 0.5, "a": 0, "b": 0.5}, {"a": 0, "b": 3, "c": 2}),
        ({"a": 0, "b": 0, "c": 1}, {"a": 0, "b": 0, "c": 5}),
        ({"a": 0, "b": 0.333, "c": 0.667}, {"a": 0, "b": 2, "c": 3}),
        ({"a": 1, "b": 0}, {"a": 5, "b": 0}),
        ({"a": 0.25, "b": 0.25, "c": 0.5}, {"a": 2, "b": 1, "c": 2}),
    ],
)
def test_quota_budgets_allocate_remainder_to_positive_shares(tmp_path, shares, expected):
    quotas = tmp_path / "quotas.json"
    quotas.write_text(json.dumps(shares), encoding="utf-8")
    for _ in range(3):
        budgets = quota_budgets(quotas, 5)
        assert budgets == expected
        assert sum(budgets.values()) == 5


def test_text_iterator_excludes_zero_share_source(tmp_path):
    quotas = tmp_path / "quotas.json"
    quotas.write_text(json.dumps({"a": 0, "b": 0.5, "c": 0.5}), encoding="utf-8")
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["禁禁禁禁禁", "乙乙乙乙乙", "丙丙丙丙丙"],
                             "source_id": ["a", "b", "c"]}), path)
    stats = sample_stats()
    docs = list(text_iterator([path], quota_budgets(quotas, 5), stats, seed=7,
                              doc_cap=5, max_chars=5, quota_field="source_id"))
    assert sorted(docs) == ["丙丙", "乙乙乙"]
    assert stats["characters"] == 5
    assert stats["by_quota"] == {"b": 3, "c": 2}


@pytest.mark.parametrize("cap", [3, 6, 10, 20])
@pytest.mark.parametrize("budget,limit", [({"s": 3}, 100), (None, 3)])
def test_remaining_quota_selects_contiguous_windows_across_document(tmp_path, cap, budget, limit):
    path = tmp_path / "sample.parquet"
    text = "甲乙丙丁戊己庚辛壬癸"
    pq.write_table(pa.table({"text": [text], "source_id": ["s"]}), path)
    def sample(seed):
        return list(text_iterator([path], budget, sample_stats(), seed=seed, doc_cap=cap,
                                  max_chars=limit, quota_field="source_id"))
    assert sample(42) == sample(42)
    assert {tuple(sample(i)) for i in range(100)} == {(text[i:i+3],) for i in range(8)}


def test_tokenizer_training_binds_sources_quotas_and_refuses_overwrite(tmp_path):
    data = tmp_path / "data"
    for split in ("train", "val"):
        (data / split).mkdir(parents=True)
    repeated = "中文数字 12345678 English text; " * 20
    pq.write_table(pa.table({"text": [repeated] * 2 + [repeated[::-1]] * 2,
                             "source_id": ["alpha", "alpha", "beta", "beta"],
                             "domain": ["general"] * 4}), data / "train" / "part.parquet", row_group_size=2)
    pq.write_table(pa.table({"text": ["validation only"]}), data / "val" / "part.parquet")
    quotas = tmp_path / "quotas.json"
    quotas.write_text(json.dumps({"alpha": 0.5, "beta": 0.5}), encoding="utf-8")
    output = tmp_path / "tokenizer-v1"
    command = [sys.executable, "-m", "scripts.tok_train", "--dataset-path", str(data),
               "--output-dir", str(output), "--max-chars", "1000", "--doc-cap", "300",
               "--vocab-size", "512", "--seed", "7", "--quota-field", "source_id",
               "--quotas-json", str(quotas)]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["sampled"]["characters"] == 1000
    assert manifest["sampled"]["by_quota"] == {"alpha": 500, "beta": 500}
    assert manifest["sampled"]["character_shares"]["by_quota"] == {"alpha": 0.5, "beta": 0.5}
    assert manifest["sampled"]["unlabeled_character_share"] == 1.0
    assert sum(manifest["sampled"]["unlabeled_unicode_categories"].values()) == 1000
    assert set(manifest["outputs"]) == {"tokenizer.json", "token_bytes.pt"}
    assert not (output / "tokenizer.pkl").exists()
    assert (output / "tokenizer.json").read_bytes() == RustBPETokenizer.from_directory(output).to_snapshot_bytes()
    assert manifest["actual_vocab_size"] == RustBPETokenizer.from_directory(output).get_vocab_size()
    report = benchmark(RustBPETokenizer.from_directory(output),
                       [("chinese", "中文训练之外的句子。"), ("digits", "2026-12-13 123456")],
                       threads=[1, 2], batch_sizes=[1, 2], repeats=2)
    assert report["tokenizer_snapshot_sha256"] == manifest["tokenizer_snapshot_sha256"]
    assert report["compression"]["chinese"]["tokens_per_character"] > 0
    assert len(report["encoding_rates"]) == 4
    reused = subprocess.run(command, capture_output=True, text=True)
    assert reused.returncode == 0, reused.stderr
    assert '"status": "reused"' in reused.stdout
    manifest_path = output / "training_manifest.json"
    assert main([*command[3:], "--verify-sampled-stream"]) == 0
    modified = {**manifest, "sampled_text_stream_sha256": "0" * 64}
    manifest_path.write_text(json.dumps(modified), encoding="utf-8")
    with pytest.raises(SystemExit) as tampered:
        main([*command[3:], "--verify-sampled-stream"])
    assert tampered.value.code == 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with (data / "train" / "part.parquet").open("ab") as stream:
        stream.write(b"changed source bytes")
    mismatch = subprocess.run(command, capture_output=True, text=True)
    assert mismatch.returncode != 0
    assert "different source or settings" in mismatch.stderr


def _shard(root, table):
    train = root / "train"
    train.mkdir(parents=True)
    pq.write_table(pa.table(table), train / "same.parquet")


@pytest.mark.parametrize("texts", [[], [""], [None, ""]])
def test_empty_sample_is_rejected_before_training_or_publication(tmp_path, monkeypatch, capsys, texts):
    data = tmp_path / "empty-data"
    _shard(data, {"text": pa.array(texts, type=pa.string())})
    output = tmp_path / "empty-tokenizer"

    def unexpected_training(*args, **kwargs):
        pytest.fail("RustBPE training started with no eligible text")

    monkeypatch.setattr(RustBPETokenizer, "train_from_iterator", unexpected_training)
    with pytest.raises(SystemExit) as rejected:
        main(["--dataset-path", str(data), "--output-dir", str(output)])
    assert rejected.value.code == 2
    assert "requires nonempty sampled text" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".empty-tokenizer.*"))


def test_reuse_rejects_a_manifest_claiming_an_empty_sample(tmp_path, capsys):
    data = tmp_path / "data"
    _shard(data, {"text": ["A small but nonempty tokenizer training corpus."]})
    output = tmp_path / "tokenizer"
    args = ["--dataset-path", str(data), "--output-dir", str(output),
            "--vocab-size", "280", "--max-chars", "100"]
    assert main(args) == 0
    manifest_path = output / "training_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sampled"].update(documents=0, characters=0, utf8_bytes=0)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = manifest_path.read_bytes()
    with pytest.raises(SystemExit) as rejected:
        main(args)
    assert rejected.value.code == 2
    assert "requires nonempty sampled text" in capsys.readouterr().err
    assert manifest_path.read_bytes() == before


def test_training_does_not_publish_an_unloadable_oversized_merge(tmp_path, capsys):
    data = tmp_path / "long-run"
    _shard(data, {"text": ["a" * 8192]})
    output = tmp_path / "tokenizer"
    with pytest.raises(SystemExit) as rejected:
        main(["--dataset-path", str(data), "--output-dir", str(output),
              "--max-chars", "8192", "--vocab-size", "300"])
    assert rejected.value.code == 2
    assert "merge token exceeds the snapshot limit of 4096 bytes" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".tokenizer.*"))


def test_ordered_shard_identity_matches_actual_sampler_and_portable_roots(tmp_path):
    left = tmp_path / "first"
    right = tmp_path / "second"
    _shard(left, {"text": ["你好吗?" * 30], "source_id": ["A"]})
    _shard(right, {"text": ["e\u0301!" * 40], "source_id": ["B"]})
    paths, _, ordered = sampling_inputs([left, right], ["left", "right"])
    swapped_paths, _, swapped = sampling_inputs([right, left], ["right", "left"])
    assert ordered["ordered_root_ids"] == ["left", "right"]
    assert swapped["ordered_root_ids"] == ["right", "left"]
    assert ordered["ordered_shards_sha256"] != swapped["ordered_shards_sha256"]
    assert ordered["shard_set_sha256"] == swapped["shard_set_sha256"]
    assert ordered["source_labels_sha256"] == swapped["source_labels_sha256"]

    relocated_left = tmp_path / "new" / "renamed-first"
    relocated_right = tmp_path / "new" / "renamed-second"
    shutil.copytree(left, relocated_left)
    shutil.copytree(right, relocated_right)
    assert sampling_inputs([relocated_left, relocated_right], ["left", "right"])[2] == ordered
    assert sampling_inputs([relocated_left, relocated_right])[2] != sampling_inputs([left, right])[2]
    with pytest.raises(ValueError, match="unique"):
        sampling_inputs([left, right], ["repeated", "repeated"])

    def digest(inputs):
        stats = sample_stats()
        docs = list(text_iterator(inputs, None, stats, seed=7, doc_cap=10,
                                  max_chars=3, quota_field=None))
        assert list(map(len, docs)) == [3]
        encoded = [doc.encode("utf-8") for doc in docs]
        manual = hashlib.sha256(b"nanochat-sampled-text-v1\x00")
        for text in encoded:
            manual.update(len(text).to_bytes(8, "big") + text)
        assert stats["utf8_bytes"] == sum(map(len, encoded))
        assert stats["stream_digest"].hexdigest() == manual.hexdigest()
        return manual.hexdigest()

    assert digest(paths) != digest(swapped_paths)
    assert digest(paths) == digest(sampling_inputs([relocated_left, relocated_right], ["left", "right"])[0])


def test_sampler_source_fallback_and_length_delimited_stream(tmp_path):
    fallback = tmp_path / "fallback"
    _shard(fallback, {"text": ["a", "a"], "source_id": [None, ""]})
    moved = tmp_path / "renamed"
    shutil.copytree(fallback, moved)
    assert sampling_inputs([fallback])[2]["ordered_shards_sha256"] == sampling_inputs([moved])[2]["ordered_shards_sha256"]
    assert sampling_inputs([fallback])[2]["source_labels_sha256"] != sampling_inputs([moved])[2]["source_labels_sha256"]

    single = tmp_path / "single"
    _shard(single, {"text": ["aa"]})
    single_stats = sample_stats()
    split_stats = sample_stats()
    params = {"seed": 7, "doc_cap": 8, "max_chars": 2, "quota_field": None}
    pieces = list(text_iterator(sampling_inputs([fallback])[0], None, split_stats, **params))
    whole = list(text_iterator(sampling_inputs([single])[0], None, single_stats, **params))
    assert "".join(pieces) == "".join(whole) == "aa"
    assert split_stats["stream_digest"].hexdigest() != single_stats["stream_digest"].hexdigest()


def test_training_identity_rechecks_python_version_and_sampling_before_reuse(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    _shard(data, {"text": ["中文数据。" * 20], "language": ["zh"]})
    directory = tmp_path / "tokenizer"
    args = ["--dataset-path", str(data), "--output-dir", str(directory),
            "--max-chars", "50", "--vocab-size", "280"]
    assert main(args) == 0
    manifest = json.loads((directory / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["sampled"]["by_language"] == {"zh": 50}
    assert manifest["sampled"]["unlabeled_unicode_categories"] == {}
    repeat = tmp_path / "repeat"
    assert main([str(repeat) if arg == str(directory) else arg for arg in args]) == 0
    repeated = json.loads((repeat / "training_manifest.json").read_text(encoding="utf-8"))
    for key in ("identity_sha256", "sampled_text_stream_sha256", "tokenizer_snapshot_sha256"):
        assert manifest[key] == repeated[key]
    monkeypatch.setattr("scripts.tok_train.platform.python_version", lambda: "0.0.0")
    with pytest.raises(SystemExit) as mismatch:
        main(args)
    assert mismatch.value.code == 2
    assert "different source or settings" in capsys.readouterr().err
