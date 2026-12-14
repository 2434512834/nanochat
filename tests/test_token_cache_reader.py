import json
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import pytest

from data.parquet.convert_to_parquet import convert_datasets
from data.parquet import token_cache
from data.parquet.token_cache import build_token_cache
from nanochat.dataset import get_parquet_paths
from nanochat.token_cache_reader import TokenCacheReader


class _ByteTokenizer:
    def __init__(self, snapshot=b"byte-tokenizer-v1"):
        self.snapshot = snapshot

    def to_snapshot_bytes(self):
        return self.snapshot

    def get_bos_token_id(self):
        return 256

    def get_vocab_size(self):
        return 257

    def get_encoding_versions(self):
        return {"test": "1"}

    def encode(self, texts, *, prepend, num_threads=8):
        assert prepend == 256
        return [[prepend, *text.encode("utf-8")] for text in texts]


@pytest.fixture
def token_cache_fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for split, texts in (
        ("train", ["first", "你好", "third", "fourth", "fifth"]),
        ("val", ["validation"]),
        ("test", ["test"]),
    ):
        (source / f"{split}.jsonl").write_text(
            "".join(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in texts),
            encoding="utf-8",
        )
    config = {
        "rows_per_shard": 3,
        "row_group_size": 2,
        "datasets": [{"name": "sample", "path": "source", "split_files": {
            split: f"{split}.jsonl" for split in ("train", "val", "test")
        }}],
    }
    convert_datasets(config, tmp_path, tmp_path / "converted")
    dataset = tmp_path / "converted" / "sample"
    cache = tmp_path / "cache"
    tokenizer = _ByteTokenizer()
    build_token_cache(dataset, cache, tokenizer, batch_size=1)
    return dataset, cache, tokenizer


def test_cached_documents_match_online_encoding_by_physical_row_group(token_cache_fixture):
    dataset, cache, tokenizer = token_cache_fixture
    paths = get_parquet_paths("train", dataset)
    assert len(paths) == 2
    with TokenCacheReader([(dataset, cache)], tokenizer, "train", paths, max_open_shards=1) as reader:
        assert len(reader.fingerprint) == 64
        assert reader.parquet_paths == [str(path) for path in paths]
        for shard_index, path in enumerate(paths):
            with pq.ParquetFile(path) as parquet:
                for group_index in range(parquet.num_row_groups):
                    texts = parquet.read_row_group(group_index, columns=["text"])["text"].to_pylist()
                    expected = tokenizer.encode(texts, prepend=256)
                    provenance = parquet.read_row_group(
                        group_index, columns=["sample_id", "source_id", "domain"],
                    ).to_pylist()
                    assert reader.read_row_group(shard_index, group_index) == expected
                    for row_index, ids in enumerate(expected):
                        assert reader.get_document_by_ref((7, shard_index, group_index, row_index)) == ids
                        assert reader.get_provenance_by_ref((7, shard_index, group_index, row_index)) == provenance[row_index]
                    assert len(reader._open) <= 1
        with pytest.raises(IndexError):
            reader.get_document(0, 0, 10)
    with pytest.raises(ValueError, match="closed"):
        reader.get_document(0, 0, 0)


def test_cache_reader_rejects_mutated_bytes_and_tokenizer(token_cache_fixture):
    dataset, cache, tokenizer = token_cache_fixture
    paths = get_parquet_paths("train", dataset)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        TokenCacheReader([(dataset, cache)], _ByteTokenizer(b"changed"), "train", paths)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    token_path = cache / manifest["splits"]["train"]["shards"][0]["token_file"]
    with token_path.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="byte mismatch"):
        TokenCacheReader([(dataset, cache)], tokenizer, "train", paths)


def test_cache_reader_requires_exact_parquet_path_order(token_cache_fixture):
    dataset, cache, tokenizer = token_cache_fixture
    paths = get_parquet_paths("train", dataset)
    with pytest.raises(ValueError, match="missing from"):
        TokenCacheReader([(dataset, cache)], tokenizer, "train", paths[:1])
    with pytest.raises(ValueError, match="No Token cache shard"):
        TokenCacheReader([(dataset, cache)], tokenizer, "train", [*paths, dataset / "unknown.parquet"])


@pytest.mark.parametrize("kind", ["source", "token", "index"])
def test_cache_reader_rejects_files_changed_after_verification(token_cache_fixture, kind):
    dataset, cache, tokenizer = token_cache_fixture
    paths = get_parquet_paths("train", dataset)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["splits"]["train"]["shards"][0]
    with TokenCacheReader([(dataset, cache)], tokenizer, "train", paths) as reader:
        assert reader.get_document(0, 0, 0)
        if kind == "token":
            # Truncate a shard after opening it. A memory-mapped read could abort Linux.
            (cache / entry["token_file"]).write_bytes(b"")
        else:
            original = dataset / entry["source_shard"] if kind == "source" else cache / entry["index_file"]
            incoming = original.with_suffix(".replacement")
            incoming.write_bytes(original.read_bytes())
            incoming.replace(original)
        with pytest.raises(ValueError, match="changed"):
            reader.read_row_group(0, 0)


def test_concurrent_cache_builds_do_not_both_tokenize(token_cache_fixture, tmp_path, monkeypatch):
    dataset, _, tokenizer = token_cache_fixture
    output = tmp_path / "concurrent"
    original_build = token_cache._build_stage
    built = []

    def instrumented(*args, **kwargs):
        built.append(True)
        return original_build(*args, **kwargs)

    def build():
        try:
            build_token_cache(dataset, output, tokenizer)
        except FileExistsError:
            return False
        return True

    monkeypatch.setattr(token_cache, "_build_stage", instrumented)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: build(), range(2))) == [False, True]
    assert len(built) == 1
    token_cache.verify_token_cache(output, dataset, tokenizer)
