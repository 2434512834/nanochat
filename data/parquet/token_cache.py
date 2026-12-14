"""Optional, versioned offline Token ID shards for converted corpora.

This module does not change the Base loader. Cache activation needs a separate
loader implementation that preserves its sampling, packing, and resume rules.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from filelock import FileLock
from nanochat.disk_preflight import check_free_space

from data.parquet.quality import sha256_bytes, sha256_file, verify_manifest


TOKEN_CACHE_VERSION = 1
TOKEN_DTYPE = "uint32-little-endian"
REQUIRED_COLUMNS = (
    "text", "sample_id", "source_id", "source_file", "source_position",
    "domain", "normalized_sha256",
)


def _tokenizer_info(tokenizer):
    snapshot_sha256 = sha256_bytes(tokenizer.to_snapshot_bytes())
    bos_id = tokenizer.get_bos_token_id()
    vocab_size = tokenizer.get_vocab_size()
    if type(bos_id) is not int or type(vocab_size) is not int or not 0 <= bos_id < vocab_size <= 2**32:
        raise ValueError("tokenizer requires valid BOS and uint32-compatible vocabulary IDs")
    return snapshot_sha256, bos_id, vocab_size


def _cache_fingerprint(source_manifest_sha256, tokenizer_sha256, bos_id):
    payload = json.dumps({
        "cache_version": TOKEN_CACHE_VERSION,
        "source_manifest_sha256": source_manifest_sha256,
        "tokenizer_snapshot_sha256": tokenizer_sha256,
        "bos_token_id": bos_id,
        "dtype": TOKEN_DTYPE,
        "append_token": None,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def _as_u32le(ids, vocab_size, bos_id):
    if not isinstance(ids, list) or not ids or ids[0] != bos_id:
        raise ValueError("tokenizer must return a nonempty BOS-prefixed ID list per document")
    if any(type(token_id) is not int or not 0 <= token_id < vocab_size for token_id in ids):
        raise ValueError("tokenizer returned an invalid Token ID")
    result = array("I", ids)
    if result.itemsize != 4:
        raise ValueError("platform uint32 storage is not four bytes")
    if sys.byteorder != "little":
        result.byteswap()
    return result.tobytes()


def _build_stage(dataset_dir, stage, source_manifest, tokenizer, batch_size, tokenizer_threads):
    tokenizer_sha256, bos_id, vocab_size = _tokenizer_info(tokenizer)
    source_manifest_sha256 = sha256_file(dataset_dir / "manifest.json")
    splits = {}
    for split, source_info in source_manifest["splits"].items():
        split_shards = []
        split_documents = split_tokens = 0
        for source_shard in source_info["shards"]:
            relative = Path(source_shard)
            token_relative = relative.with_suffix(".tokens.u32le")
            index_relative = relative.with_suffix(".docs.jsonl")
            token_path = stage / token_relative
            index_path = stage / index_relative
            token_path.parent.mkdir(parents=True, exist_ok=True)
            parquet = pq.ParquetFile(dataset_dir / relative)
            if not set(REQUIRED_COLUMNS).issubset(parquet.schema_arrow.names):
                raise ValueError(f"{source_shard}: provenance columns are required for Token cache")
            documents = tokens = 0
            with token_path.open("wb") as token_stream, index_path.open("w", encoding="utf-8") as index_stream:
                for batch in parquet.iter_batches(batch_size=batch_size, columns=list(REQUIRED_COLUMNS)):
                    rows = batch.to_pylist()
                    encoded = tokenizer.encode(
                        [row["text"] for row in rows], prepend=bos_id, num_threads=tokenizer_threads,
                    )
                    if not isinstance(encoded, list) or len(encoded) != len(rows):
                        raise ValueError("tokenizer returned a different document count")
                    for row, ids in zip(rows, encoded):
                        token_stream.write(_as_u32le(ids, vocab_size, bos_id))
                        index_stream.write(json.dumps({
                            "sample_id": row["sample_id"], "source_id": row["source_id"],
                            "source_file": row["source_file"], "source_position": row["source_position"],
                            "domain": row["domain"], "normalized_sha256": row["normalized_sha256"],
                            "token_offset": tokens, "token_length": len(ids),
                        }, ensure_ascii=False) + "\n")
                        documents += 1
                        tokens += len(ids)
            split_shards.append({
                "source_shard": source_shard,
                "token_file": token_relative.as_posix(), "index_file": index_relative.as_posix(),
                "documents": documents, "tokens": tokens,
                "token_size_bytes": token_path.stat().st_size, "token_sha256": sha256_file(token_path),
                "index_size_bytes": index_path.stat().st_size, "index_sha256": sha256_file(index_path),
            })
            split_documents += documents
            split_tokens += tokens
        splits[split] = {"documents": split_documents, "tokens": split_tokens, "shards": split_shards}
    result = {
        "cache_version": TOKEN_CACHE_VERSION,
        "dtype": TOKEN_DTYPE,
        "source_manifest_sha256": source_manifest_sha256,
        "source_fingerprint": source_manifest.get("source_fingerprint"),
        "cleaning_fingerprint": source_manifest.get("cleaning_fingerprint"),
        "normalization_version": source_manifest.get("normalization_version"),
        "tokenizer_snapshot_sha256": tokenizer_sha256,
        "tokenizer_encoding_versions": tokenizer.get_encoding_versions(),
        "bos_token_id": bos_id,
        "vocab_size": vocab_size,
        "append_token": None,
        "cache_fingerprint": _cache_fingerprint(source_manifest_sha256, tokenizer_sha256, bos_id),
        "splits": splits,
    }
    (stage / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def build_token_cache(
    dataset_dir: str | Path, output_dir: str | Path, tokenizer, *,
    batch_size: int = 256, tokenizer_threads: int = 8,
) -> dict:
    """Build an immutable cache from a verified converted dataset."""
    if type(batch_size) is not int or batch_size < 1 or type(tokenizer_threads) is not int or tokenizer_threads < 1:
        raise ValueError("batch_size and tokenizer_threads must be positive integers")
    dataset = Path(dataset_dir).resolve()
    output = Path(output_dir).resolve()
    if output == dataset or output.is_relative_to(dataset):
        raise ValueError("Token cache output must be outside the source dataset")
    if output.exists():
        raise FileExistsError(f"Token cache output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(output.parent / f".{output.name}.token-cache.lock"):
        if output.exists():
            raise FileExistsError(f"Token cache output already exists: {output}")
        verify_manifest(dataset)
        source_manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
        source_bytes = sum(
            (dataset / shard).stat().st_size
            for split in source_manifest["splits"].values() for shard in split["shards"]
        )
        # Token IDs and JSONL indexes may expand compressed Parquet several fold.
        check_free_space(output, source_bytes * 6, label="Token cache and staging")
        with TemporaryDirectory(prefix=".token-cache-", dir=output.parent) as temporary:
            stage = Path(temporary) / "dataset"
            stage.mkdir()
            manifest = _build_stage(dataset, stage, source_manifest, tokenizer, batch_size, tokenizer_threads)
            verify_token_cache(stage, dataset, tokenizer)
            if output.exists():
                raise FileExistsError(f"Token cache output already exists: {output}")
            stage.rename(output)
    return manifest


def verify_token_cache(cache_dir: str | Path, dataset_dir: str | Path, tokenizer) -> dict:
    """Reject stale source/tokenizer versions and mutated cache bytes."""
    cache = Path(cache_dir).resolve()
    dataset = Path(dataset_dir).resolve()
    verify_manifest(dataset)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    tokenizer_sha256, bos_id, vocab_size = _tokenizer_info(tokenizer)
    source_sha256 = sha256_file(dataset / "manifest.json")
    if manifest.get("cache_version") != TOKEN_CACHE_VERSION or manifest.get("dtype") != TOKEN_DTYPE:
        raise ValueError("unsupported Token cache format version or dtype")
    if (
        manifest.get("source_manifest_sha256") != source_sha256
        or manifest.get("tokenizer_snapshot_sha256") != tokenizer_sha256
        or manifest.get("bos_token_id") != bos_id
        or manifest.get("vocab_size") != vocab_size
        or manifest.get("append_token", "missing") is not None
        or manifest.get("tokenizer_encoding_versions") != tokenizer.get_encoding_versions()
        or manifest.get("cache_fingerprint") != _cache_fingerprint(source_sha256, tokenizer_sha256, bos_id)
    ):
        raise ValueError("Token cache source or tokenizer fingerprint mismatch; rebuild required")
    source_manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest.get("splits", {})) != set(source_manifest["splits"]):
        raise ValueError("Token cache split list differs from source")
    if any(manifest.get(key) != source_manifest.get(key) for key in (
        "source_fingerprint", "cleaning_fingerprint", "normalization_version",
    )):
        raise ValueError("Token cache cleaning/source version mismatch; rebuild required")
    expected_files = set()
    verified_shards = total_documents = total_tokens = 0
    for split, split_info in source_manifest["splits"].items():
        cached_split = manifest["splits"].get(split)
        if cached_split is None or [shard["source_shard"] for shard in cached_split["shards"]] != split_info["shards"]:
            raise ValueError(f"Token cache shard list differs from source split {split}")
        split_documents = split_tokens = 0
        for shard in cached_split["shards"]:
            token_relative = shard["token_file"]
            index_relative = shard["index_file"]
            expected_files.update((token_relative, index_relative))
            for relative, size_key, hash_key in (
                (token_relative, "token_size_bytes", "token_sha256"),
                (index_relative, "index_size_bytes", "index_sha256"),
            ):
                path = (cache / relative).resolve()
                if not path.is_relative_to(cache):
                    raise ValueError(f"Token cache path escapes directory: {relative}")
                if path.stat().st_size != shard[size_key] or sha256_file(path) != shard[hash_key]:
                    raise ValueError(f"Token cache byte mismatch: {relative}")
            offset = count = 0
            with (cache / index_relative).open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["token_offset"] != offset or type(row["token_length"]) is not int or row["token_length"] < 1:
                        raise ValueError(f"Token cache document offsets are invalid: {index_relative}")
                    offset += row["token_length"]
                    count += 1
            if count != shard["documents"] or offset != shard["tokens"] or shard["token_size_bytes"] != 4 * offset:
                raise ValueError(f"Token cache document index disagrees with token bytes: {token_relative}")
            source_rows = pq.read_metadata(dataset / shard["source_shard"]).num_rows
            if count != source_rows:
                raise ValueError(f"Token cache document count disagrees with source Parquet shard: {shard['source_shard']}")
            split_documents += count
            split_tokens += offset
            verified_shards += 1
        if split_documents != cached_split["documents"] or split_tokens != cached_split["tokens"]:
            raise ValueError(f"Token cache split counts disagree: {split}")
        if split_documents != split_info["rows"]:
            raise ValueError(f"Token cache document count disagrees with source split {split}")
        total_documents += split_documents
        total_tokens += split_tokens
    actual_files = {
        path.relative_to(cache).as_posix()
        for path in cache.rglob("*") if path.is_file() and path.name != "manifest.json"
    }
    if actual_files != expected_files:
        raise ValueError("Token cache files on disk do not match manifest")
    return {"status": "ok", "verified_shards": verified_shards, "documents": total_documents, "tokens": total_tokens}


def benchmark_token_cache(
    cache_dir: str | Path, dataset_dir: str | Path, tokenizer, *, repeats: int = 3,
    batch_size: int = 256, tokenizer_threads: int = 8,
) -> dict:
    """Compare CPU source read+encode against cache read, excluding cache build."""
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("repeats must be between 1 and 20")
    verify_token_cache(cache_dir, dataset_dir, tokenizer)
    cache = Path(cache_dir).resolve()
    dataset = Path(dataset_dir).resolve()
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    source_times = []
    cache_times = []
    for _ in range(repeats):
        started = time.perf_counter()
        source_tokens = 0
        for split in manifest["splits"].values():
            for shard in split["shards"]:
                parquet = pq.ParquetFile(dataset / shard["source_shard"])
                for batch in parquet.iter_batches(batch_size=batch_size, columns=["text"]):
                    encoded = tokenizer.encode(batch.column(0).to_pylist(), prepend=manifest["bos_token_id"], num_threads=tokenizer_threads)
                    source_tokens += sum(map(len, encoded))
        source_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        cached_tokens = 0
        for split in manifest["splits"].values():
            for shard in split["shards"]:
                with (cache / shard["token_file"]).open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        cached_tokens += len(chunk) // 4
        cache_times.append(time.perf_counter() - started)
        if source_tokens != cached_tokens:
            raise ValueError("source encoding and cache Token ID counts disagree")
    return {
        "source_read_encode_median_seconds": statistics.median(source_times),
        "cache_read_median_seconds": statistics.median(cache_times),
        "tokens": source_tokens, "repeats": repeats,
        "scope": "CPU input stage only; excludes packing, model computation, and training",
    }
