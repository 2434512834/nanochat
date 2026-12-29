"""Reconcile conversion totals and measure tokenization before formal Base training."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import pyarrow.parquet as pq

from data.parquet.quality import sha256_file, verify_manifest
from nanochat.tokenizer import get_tokenizer, tokenizer_artifact_info


def reconcile(manifest):
    quality = manifest["quality_report"]
    read, accepted, rejected = (quality[k] for k in ("rows_read", "rows_accepted", "rows_rejected"))
    dropped = quality["exact_duplicates"]["dropped"]
    if (read != accepted + rejected or quality["rows_after_quality_rules"] != accepted + dropped
            or not 0 <= dropped <= rejected or accepted != sum(s["rows"] for s in manifest["splits"].values())):
        raise ValueError("Raw and converted row counts do not reconcile")
    for field in ("rows_read", "rows_accepted", "rows_rejected"):
        if sum(source[field] for source in quality["by_source"].values()) != quality[field]:
            raise ValueError(f"Source accounting mismatch for {field}")
    for source in quality["by_source"].values():
        if source["rows_read"] != source["rows_accepted"] + source["rows_rejected"]:
            raise ValueError("Per-source row counts do not reconcile")
    return dict(raw=read, filtered=rejected - dropped, duplicates_dropped=dropped, accepted=accepted)


def audit(directory, tokenizer, context, sample_size=256, seed=42):
    if min(context, sample_size) <= 0:
        raise ValueError("Context and sample size must be positive")
    directory = Path(directory)
    verify_manifest(directory, reject_cross_split=True)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_bytes())
    report = dict(rows=reconcile(manifest), manifest_sha256=sha256_file(path), context=context,
                  tokenizer_sha256=hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest(),
                  vocab_size=tokenizer.get_vocab_size(), seed=seed, sample_size=sample_size, splits={})
    rng = random.Random(seed)
    for split in ("train", "val"):
        counts = defaultdict(int)
        samples = defaultdict(list)
        for shard in sorted(manifest["splits"][split]["shards"]):
            with pq.ParquetFile(directory / shard) as parquet:
                for batch in parquet.iter_batches(batch_size=1024, columns=["domain", "text"]):
                    for domain, text in zip(batch.column("domain").to_pylist(), batch.column("text").to_pylist()):
                        counts[domain] += 1
                        pool = samples[domain]
                        if len(pool) < sample_size:
                            pool.append(text)
                        else:
                            index = rng.randrange(counts[domain])
                            if index < sample_size:
                                pool[index] = text
        if not counts or sum(counts.values()) != manifest["splits"][split]["rows"]:
            raise ValueError(f"Physical row count mismatch for {split}")
        report["splits"][split] = {}
        for domain, texts in samples.items():
            lengths, used = [], set()
            for text in texts:
                tokens = tokenizer.encode(text)
                if not tokens or tokenizer.decode(tokens) != text:
                    raise ValueError(f"Tokenizer roundtrip failed for {split}/{domain}")
                used.update(tokens)
                lengths.append(len(tokens))
            report["splits"][split][domain] = dict(
                rows=counts[domain], sampled=len(texts), distinct_tokens=len(used),
                bytes_per_token=sum(len(t.encode()) for t in texts) / sum(lengths),
                p95_tokens=sorted(lengths)[math.ceil(.95 * len(lengths)) - 1],
                over_context=sum(n > context for n in lengths))
    return report


def check_lccc_splits(directory, tokenizer, context):
    from nanochat.chat_protocol import render_complete_supervised_prefix
    from scripts.chat_sft_core import ConversationPacker
    from scripts.sft_admission import reject_rendered_overlap
    from tasks.lccc import LCCC

    end = tokenizer.encode_special("<|assistant_end|>")

    def render(row):
        return render_complete_supervised_prefix(tokenizer, row, context + 1, end)

    def pack(split):
        return ConversationPacker(LCCC(directory, split), render, tokenizer.get_bos_token_id(),
                                  context + 1, 1)

    reject_rendered_overlap(pack("train"), pack("val"), test=pack("test"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-sha256", help="Independently trusted tokenizer snapshot SHA-256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--sample-size", type=int, default=256)
    parser.add_argument("--check-lccc-splits", action="store_true")
    args = parser.parse_args()
    tokenizer = get_tokenizer(args.tokenizer, expected_sha256=args.tokenizer_sha256)
    report = audit(args.dataset, tokenizer, args.context, args.sample_size)
    # Artifact location is runtime context. Keep the saved audit identity portable.
    print(json.dumps(tokenizer_artifact_info(tokenizer), ensure_ascii=False), file=sys.stderr)
    if args.check_lccc_splits:
        check_lccc_splits(args.dataset, tokenizer, args.context)
        report["rendered_split_check"] = "train-val-test-v1"
    content = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output.exists():
        if args.output.read_text(encoding="utf8") != content:
            parser.error("Pretraining audit differs from the saved report")
    else:
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(content)
    print(content)


if __name__ == "__main__":
    main()
