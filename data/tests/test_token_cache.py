import json
import struct

import pyarrow.parquet as pq
import pytest

from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import sha256_file
from data.parquet.token_cache import benchmark_token_cache, build_token_cache, verify_token_cache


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

    def encode(self, texts, prepend=None, num_threads=8):
        assert prepend == 256
        return [[prepend, *text.encode("utf-8")] for text in texts]


def _source_dataset(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for split, values in (("train", ["你好", "abcd"]), ("val", ["check"]), ("test", ["done"])):
        (source / f"{split}.jsonl").write_text(
            "".join(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in values),
            encoding="utf-8",
        )
    config = {"datasets": [{"name": "sample", "path": "source", "split_files": {
        split: f"{split}.jsonl" for split in ("train", "val", "test")
    }}]}
    convert_datasets(config, tmp_path, tmp_path / "converted")
    return tmp_path / "converted" / "sample"


def test_token_cache_preserves_document_ids_offsets_and_bytes(tmp_path):
    dataset = _source_dataset(tmp_path)
    cache = tmp_path / "cache"
    tokenizer = _ByteTokenizer()
    manifest = build_token_cache(dataset, cache, tokenizer, batch_size=1)
    assert manifest["dtype"] == "uint32-little-endian"
    assert manifest["splits"]["train"]["documents"] == 2
    assert verify_token_cache(cache, dataset, tokenizer) == {
        "status": "ok", "verified_shards": 3, "documents": 4,
        "tokens": sum(split["tokens"] for split in manifest["splits"].values()),
    }
    shard = manifest["splits"]["train"]["shards"][0]
    index = [json.loads(line) for line in (cache / shard["index_file"]).read_text(encoding="utf-8").splitlines()]
    source_rows = pq.read_table(dataset / shard["source_shard"]).to_pylist()
    assert [row["sample_id"] for row in index] == [row["sample_id"] for row in source_rows]
    assert index[0]["token_offset"] == 0
    assert index[1]["token_offset"] == index[0]["token_length"]
    raw = (cache / shard["token_file"]).read_bytes()
    token_ids = list(struct.unpack("<" + "I" * (len(raw) // 4), raw))
    assert token_ids == [token for row in source_rows for token in tokenizer.encode([row["text"]], prepend=256)[0]]
    benchmark = benchmark_token_cache(cache, dataset, tokenizer, repeats=1, batch_size=1)
    assert benchmark["tokens"] == sum(split["tokens"] for split in manifest["splits"].values())
    assert "CPU input stage only" in benchmark["scope"]


def test_token_cache_rejects_stale_versions_and_mutated_bytes(tmp_path):
    dataset = _source_dataset(tmp_path)
    cache = tmp_path / "cache"
    tokenizer = _ByteTokenizer()
    manifest = build_token_cache(dataset, cache, tokenizer)
    with pytest.raises(FileExistsError):
        build_token_cache(dataset, cache, tokenizer)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_token_cache(cache, dataset, _ByteTokenizer(snapshot=b"changed"))

    token_file = cache / manifest["splits"]["train"]["shards"][0]["token_file"]
    with token_file.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="byte mismatch"):
        verify_token_cache(cache, dataset, tokenizer)

    token_file.write_bytes(token_file.read_bytes()[:-1])
    source_manifest = dataset / "manifest.json"
    source_data = json.loads(source_manifest.read_text(encoding="utf-8"))
    source_data["seed"] += 1
    source_manifest.write_text(json.dumps(source_data), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_token_cache(cache, dataset, tokenizer)


def test_token_cache_verify_rejects_missing_source_document(tmp_path):
    dataset = _source_dataset(tmp_path)
    cache = tmp_path / "cache"
    tokenizer = _ByteTokenizer()
    build_token_cache(dataset, cache, tokenizer)

    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train = manifest["splits"]["train"]
    shard = train["shards"][0]
    index_path = cache / shard["index_file"]
    token_path = cache / shard["token_file"]
    index_lines = index_path.read_text(encoding="utf-8").splitlines()
    missing = json.loads(index_lines[-1])
    index_path.write_text(index_lines[0] + "\n", encoding="utf-8")
    token_path.write_bytes(token_path.read_bytes()[:4 * missing["token_offset"]])
    for counts in (train, shard):
        counts["documents"] -= 1
        counts["tokens"] -= missing["token_length"]
    for path, prefix in ((index_path, "index"), (token_path, "token")):
        shard[f"{prefix}_size_bytes"] = path.stat().st_size
        shard[f"{prefix}_sha256"] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="source Parquet shard"):
        verify_token_cache(cache, dataset, tokenizer)
