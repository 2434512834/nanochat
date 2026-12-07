"""Benchmark the native BPE backend using a reproducible synthetic corpus."""

import argparse
import hashlib
import json
import os
import random
import resource
from time import perf_counter, process_time

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, TOKENIZER_ADDED_TOKENS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffer-size", type=int, default=2048)
    args = parser.parse_args()
    import rustbpe

    tokenizer = rustbpe.Tokenizer()
    setup = perf_counter()
    rng = random.Random(42)
    alphabet = [chr(codepoint) for codepoint in range(0x4E00, 0x4E00 + 350)]
    docs = [" ".join("".join(rng.choices(alphabet, k=8)) for _ in range(12)) for _ in range(2400)]
    corpus_seconds = perf_counter() - setup
    start = perf_counter()
    cpu_start = process_time()
    tokenizer.train_from_iterator(
        iter(docs), 13_000 - len(TOKENIZER_ADDED_TOKENS),
        buffer_size=args.buffer_size, pattern=SPLIT_PATTERN,
    )
    cpu_seconds = process_time() - cpu_start
    train_seconds = perf_counter() - start
    start = perf_counter()
    ranks = sorted((bytes(token).hex(), rank) for token, rank in tokenizer.get_mergeable_ranks())
    fingerprint = hashlib.sha256(json.dumps(ranks).encode()).hexdigest()
    export_seconds = perf_counter() - start
    chars = sum(map(len, docs))
    print(json.dumps({
        "scope": "synthetic_chinese", "documents": len(docs), "characters": chars,
        "utf8_bytes": sum(len(text.encode()) for text in docs),
        "buffer_size": args.buffer_size, "rayon_threads": os.getenv("RAYON_NUM_THREADS"),
        "corpus_seconds": corpus_seconds, "train_seconds": train_seconds,
        "export_seconds": export_seconds, "cpu_seconds": cpu_seconds,
        "average_cores": cpu_seconds / train_seconds, "train_chars_per_second": chars / train_seconds,
        "rank_sha256": fingerprint, "native_stats": tokenizer.get_last_training_stats(),
        "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, indent=2))


if __name__ == "__main__":
    main()
