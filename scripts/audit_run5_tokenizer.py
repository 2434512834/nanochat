"""Check the Run 5 Wikipedia tokenizer on independent text and Unicode probes."""

import argparse
from itertools import islice
import json
from pathlib import Path
import statistics
from time import perf_counter

import pyarrow.parquet as pq

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKEN_IDS_V1, tokenizer_sha256
from scripts.bench_tokenizer_zh import PROBES, text_metrics


def validation_texts(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name in manifest["splits"]["val"]["shards"]:
        with pq.ParquetFile(root / name) as shard:
            for batch in shard.iter_batches(batch_size=512, columns=["text"]):
                yield from batch.column(0).to_pylist()


def audit(dataset, directory):
    tokenizer = RustBPETokenizer.from_directory(directory)
    if tokenizer.get_vocab_size() != 16384:
        raise ValueError("Run 5 requires a vocabulary of 16384")
    actual_special = {name: tokenizer.encode_special(name) for name in sorted(tokenizer.get_special_tokens())}
    if actual_special != SPECIAL_TOKEN_IDS_V1:
        raise ValueError("Unexpected special token mapping")
    texts = list(islice(validation_texts(dataset), 4000))
    if len(texts) != 4000:
        raise ValueError("Insufficient Wikipedia validation documents")
    metrics = text_metrics(tokenizer, texts)
    probes = {name: text_metrics(tokenizer, examples) for name, examples in PROBES.items()}
    start = perf_counter()
    encoded = tokenizer.encode(texts, num_threads=4)
    encode_seconds = perf_counter() - start
    start = perf_counter()
    decoded = [tokenizer.decode(row) for row in encoded]
    decode_seconds = perf_counter() - start
    if decoded != texts:
        raise ValueError("Parallel batch encoding did not round-trip")
    bos = tokenizer.get_bos_token_id()
    if any(tokenizer.encode(text, prepend=bos) != [bos, *ids]
           for text, ids in zip(texts[:64], encoded[:64], strict=True)):
        raise ValueError("Inconsistent BOS insertion")
    lengths = list(map(len, encoded))
    percentiles = statistics.quantiles(lengths, n=100)
    cjk = sum(0x4E00 <= ord(ch) <= 0x9FFF for text in texts for ch in text)
    single_bytes = {token for token in set().union(*map(set, encoded))
                    if len(tokenizer.decode_single_token_bytes(token)) == 1}
    non_ascii_bytes = {token for token in single_bytes if tokenizer.decode_single_token_bytes(token)[0] >= 128}
    return {
        "tokenizer_sha256": tokenizer_sha256(tokenizer), "vocab_size": tokenizer.get_vocab_size(),
        "special_ids": actual_special, "validation": metrics, "probes": probes,
        "cjk_unified_chars_per_token": cjk / metrics["tokens"],
        "single_byte_token_fraction": sum(token in single_bytes for row in encoded for token in row) / metrics["tokens"],
        "non_ascii_byte_token_fraction": sum(token in non_ascii_bytes for row in encoded
                                            for token in row) / metrics["tokens"],
        "tokens_per_doc_p50_p90_p99": [percentiles[i] for i in (49, 89, 98)],
        "encode_tokens_per_second": metrics["tokens"] / encode_seconds,
        "decode_tokens_per_second": metrics["tokens"] / decode_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.dataset, args.tokenizer), ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
