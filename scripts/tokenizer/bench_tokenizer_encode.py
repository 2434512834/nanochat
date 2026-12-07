"""Compare native and tiktoken encoding throughput on fixed multilingual probes."""

import hashlib
import json
import os
import random
import resource
from time import perf_counter

import rustbpe
import tiktoken

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, TOKENIZER_ADDED_TOKENS


def main():
    rng = random.Random(42)
    alphabet = [chr(i) for i in range(0x4E00, 0x4E00 + 350)]
    corpus = [" ".join("".join(rng.choices(alphabet, k=8)) for _ in range(12)) for _ in range(2400)]
    native = rustbpe.Tokenizer()
    native.train_from_iterator(iter(corpus), 13_000 - len(TOKENIZER_ADDED_TOKENS), pattern=SPLIT_PATTERN)
    runtime = tiktoken.Encoding(
        name="encode-benchmark", pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes(token): rank for token, rank in native.get_mergeable_ranks()},
        special_tokens={},
    )
    methods = {
        "native_single": lambda docs: [native.encode(doc) for doc in docs],
        "native_batch": native.batch_encode,
        "tiktoken_single": lambda docs: [runtime.encode_ordinary(doc) for doc in docs],
        "tiktoken_batch": lambda docs: runtime.encode_ordinary_batch(docs, num_threads=4),
    }
    rows = []
    for group, phrase in {
        "chinese": "人工智能正在发展，今天的天气很好。\n",
        "mixed": "中文 English 组合 e\u0301 𠮷野家\n",
        "math": "∑₀⁹+√9≈∞ x²+y²=z² 358+467 3.1415926\n",
        "digits": "123456789 202612071523 00123456789 １２３４５\n",
        "emoji": "🙂👨‍👩‍👧‍👦🧑🏽‍💻❤️🇨🇳👍🏻\n",
    }.items():
        document = phrase * 64
        docs = [document] * (1_000_000 // len(document) + 1)
        expected = runtime.encode_ordinary(document)
        digest = hashlib.sha256(document.encode() * len(docs)).hexdigest()
        for name, encode in methods.items():
            start = perf_counter()
            ids = encode(docs)
            elapsed = perf_counter() - start
            if len(ids) != len(docs) or any(row != expected for row in ids):
                raise ValueError(f"Encoder mismatch for {group}/{name}")
            rows.append({
                "group": group, "encoder": name, "seconds": elapsed, "input_sha256": digest,
                "chars_per_second": len(document) * len(docs) / elapsed,
                "tokens_per_second": len(expected) * len(docs) / elapsed,
                "mb_per_second": len(document.encode()) * len(docs) / elapsed / 10**6,
            })
            del ids
    print(json.dumps({
        "rows": rows, "rayon_threads": os.getenv("RAYON_NUM_THREADS"), "tiktoken_threads": 4,
        "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, indent=2))


if __name__ == "__main__":
    main()
