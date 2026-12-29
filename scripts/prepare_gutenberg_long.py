"""Stream one Gutenberg record from ModelScope into a CPT Parquet shard."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from nanochat.tokenizer import RustBPETokenizer


DATASET = "common-pile/project_gutenberg_filtered"
REVISION = "0085662f59d69c7c54eb6051e9652c9322f84846"
SHARD = "project_gutenberg-dolma-0000.json.gz"
URL = f"https://www.modelscope.cn/datasets/{DATASET}/resolve/{REVISION}/{SHARD}"
MIN_TOKENS = 1_048_577


def find_record(response, document_id):
    response.raw.decode_content = False
    with gzip.GzipFile(fileobj=response.raw) as stream:
        for line in stream:
            record = json.loads(line)
            if str(record["id"]) == document_id:
                return record
    raise ValueError(f"Document {document_id} not found in {SHARD}")


def encoding_sha256(tokenizer):
    """Hash the actual tiktoken vocabulary, including its special tokens."""
    digest = hashlib.sha256()
    for token, rank in sorted(tokenizer.enc._mergeable_ranks.items(), key=lambda item: item[1]):
        digest.update(len(token).to_bytes(4, "big"))
        digest.update(token)
        digest.update(rank.to_bytes(4, "big"))
    for token, rank in sorted(tokenizer.enc._special_tokens.items()):
        digest.update(token.encode("utf-8"))
        digest.update(rank.to_bytes(4, "big"))
    return digest.hexdigest()


def prepare(output, *, document_id="100", tokenizer_name="gpt2", min_tokens=MIN_TOKENS,
            split="train"):
    tokenizer = RustBPETokenizer.from_pretrained(tokenizer_name)
    with requests.get(URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        record = find_record(response, document_id)
    text = record["text"]
    tokens = tokenizer.encode(text)
    count = len(tokens)
    if count < min_tokens:
        raise ValueError(f"Document {document_id} has {count} tokens; need {min_tokens}")
    output = Path(output)
    destination = output / split
    destination.mkdir(parents=True, exist_ok=True)
    shard = destination / f"gutenberg-{document_id}.parquet"
    pq.write_table(pa.table({"text": [text]}), shard, compression="zstd")
    metadata = record.get("metadata", {})
    manifest = {
        "dataset": DATASET, "dataset_revision": REVISION, "source_shard": SHARD,
        "source_url": URL, "document_id": document_id, "title": metadata.get("title"),
        "license": metadata.get("license"), "original_url": metadata.get("url"),
        "source": record.get("source"), "provenance": metadata.get("provenance"),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "parquet_sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
        "tokenizer": tokenizer_name, "tokenizer_sha256": encoding_sha256(tokenizer),
        "token_count": count, "continuous_supervised_tokens": count - 1,
        "parquet": str(shard),
    }
    (output / f"source-{document_id}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--document-id", default="100")
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--min-tokens", type=int, default=MIN_TOKENS)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, document_id=args.document_id,
                             tokenizer_name=args.tokenizer, min_tokens=args.min_tokens,
                             split=args.split), indent=2))


if __name__ == "__main__":
    main()
