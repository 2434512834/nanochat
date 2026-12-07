"""Measure end-to-end Python and native pretokenization on the same probes."""

import argparse
import json
import resource
from time import perf_counter

import regex

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("python", "rust"), required=True)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.engine == "rust":
        import rustbpe

        tokenizer = rustbpe.Tokenizer()
        tokenizer.train_from_iterator(iter(["abcabc"]), 257, pattern=SPLIT_PATTERN)
        split = tokenizer.pretokenize
    else:
        split = regex.compile(SPLIT_PATTERN).findall

    cases = {
        "short_chinese": "今天的天气很好。",
        "long_chinese": "今天的天气很好。" * 1024,
        "mixed": "人工智能 AI meets 中文。\n" * 128,
        "punctuation": "，。！？；：…… <= != !== " * 128,
        "digits": "１２３４５ 2026-12-07 3.14159\n" * 128,
        "emoji": "🙂🧑🏽‍💻❤️🇨🇳\r\n" * 128,
        "long_whitespace": " " * 4096 + "a",
    }
    rows = {}
    for name, text in cases.items():
        assert "".join(split(text)) == text
        started = perf_counter()
        for _ in range(args.repeat):
            split(text)
        seconds = perf_counter() - started
        chars = len(text) * args.repeat
        byte_count = len(text.encode()) * args.repeat
        rows[name] = {
            "characters": chars, "utf8_bytes": byte_count, "seconds": seconds,
            "chars_per_second": chars / seconds, "mb_per_second": byte_count / seconds / 10**6,
        }
    print(json.dumps({
        "engine": args.engine, "rows": rows,
        "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, indent=2))


if __name__ == "__main__":
    main()
