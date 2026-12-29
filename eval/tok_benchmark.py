"""Measure a bound tokenizer's compression and in-memory CPU encoding rate.

Optional JSONL rows need ``category`` and ``text``. The built-in slices are a
small regression probe; use a held-out file for corpus or release decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from nanochat.tokenizer import get_tokenizer, tokenizer_artifact_info

try:
    import resource
except ImportError:  # Native Windows has no resource module.
    resource = None


BUILTIN_SLICES = (
    ("chinese", "今天上午，研究团队公布了一项关于海洋生态的新发现。"),
    ("chinese", "请根据给定材料回答问题，并逐步核对事实与数字。"),
    ("digits", "订单编号 000123456789，金额 123456.78 元，增长率 12.5%。"),
    ("digits", "计算 987 + 654 = 1641；下一组是 123 + 456 = 579。"),
    ("dates", "2026-12-13 17:00:00（北京时间）；2027/01/02 08:30。"),
    ("mixed", "API 返回 status=200，耗时 12.8 ms；用户说“已经收到”。"),
    ("rare_cjk", "龘、鱻、麤、靐等生僻字与常见汉字混排。"),
    ("formula", "f(x)=x²+2x+1；若 x∈ℝ，求 ∫₀¹ f(x)dx。"),
)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction + 0.5)))]


def _grid(value: str) -> list[int]:
    try:
        grid = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise ValueError("thread and batch grids must be comma-separated integers") from error
    if not grid or any(item < 1 for item in grid) or len(grid) != len(set(grid)):
        raise ValueError("thread and batch grids must contain distinct positive integers")
    return grid


def _peak_rss_kib():
    if resource is None:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / 1024 if sys.platform == "darwin" else value


def benchmark(tokenizer, samples: list[tuple[str, str]], *, context_tokens: int = 2048,
              threads: list[int] | None = None, batch_sizes: list[int] | None = None,
              repeats: int = 3) -> dict:
    if not samples or any(not category or not text for category, text in samples):
        raise ValueError("samples need nonempty category and text")
    if any(type(value) is not int or value < 1 for value in (context_tokens, repeats)):
        raise ValueError("context_tokens and repeats must be positive")
    threads = threads or [1, 4, 8]
    batch_sizes = batch_sizes or [16, 256]
    categories = defaultdict(list)
    for category, sample in samples:
        ids = tokenizer.encode(sample)
        if tokenizer.decode(ids) != sample:
            raise ValueError(f"tokenizer round-trip failed in {category}")
        categories[category].append((len(sample), len(sample.encode("utf-8")), len(ids)))
    compression = {}
    for category, entries in sorted(categories.items()):
        chars = sum(item[0] for item in entries)
        byte_count = sum(item[1] for item in entries)
        tokens = sum(item[2] for item in entries)
        per_sample = [item[2] / item[0] for item in entries]
        compression[category] = {
            "samples": len(entries), "characters": chars, "utf8_bytes": byte_count,
            "tokens": tokens, "tokens_per_character": tokens / chars,
            "bytes_per_token": byte_count / tokens,
            "context_character_estimate": context_tokens * chars / tokens,
            "sample_tokens_per_character_p50": _percentile(per_sample, 0.5),
            "sample_tokens_per_character_p90": _percentile(per_sample, 0.9),
        }
    texts = [text for _, text in samples]
    char_count = sum(map(len, texts))
    rates = []
    for batch_size in batch_sizes:
        for thread_count in threads:
            trials = []
            for _ in range(repeats):
                started = time.perf_counter()
                cpu_started = time.process_time()
                token_count = 0
                for start in range(0, len(texts), batch_size):
                    token_count += sum(map(len, tokenizer.encode(texts[start:start + batch_size], num_threads=thread_count)))
                wall = time.perf_counter() - started
                cpu = time.process_time() - cpu_started
                trials.append((wall, cpu, token_count))
            if len({entry[2] for entry in trials}) != 1:
                raise ValueError("encoding results changed between runs")
            median_wall = statistics.median(item[0] for item in trials)
            rates.append({"batch_size": batch_size, "threads": thread_count,
                          "characters_per_second": char_count / median_wall,
                          "tokens_per_second": token_count / median_wall,
                          "first_wall_seconds": trials[0][0],
                          "subsequent_median_wall_seconds": statistics.median(item[0] for item in trials[1:]) if repeats > 1 else None,
                          "median_cpu_seconds": statistics.median(item[1] for item in trials),
                          "process_peak_rss_kib_upper_bound": _peak_rss_kib()})
    return {"schema_version": 1,
            "tokenizer_snapshot_sha256": hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest(),
            "sample_sha256": hashlib.sha256(json.dumps(samples, ensure_ascii=False).encode("utf-8")).hexdigest(),
            "vocab_size": tokenizer.get_vocab_size(), "context_tokens": context_tokens,
            "compression": compression, "encoding_rates": rates,
            "scope": "in-memory CPU encoding; excludes Parquet IO, packing and model training",
            "sample_provenance": "caller_supplied_or_builtin_probe"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--tokenizer-sha256", help="Independently trusted tokenizer snapshot SHA-256")
    parser.add_argument("--samples-jsonl", type=Path, help="Held-out JSONL with category and text")
    parser.add_argument("--context-tokens", type=int, default=2048)
    parser.add_argument("--threads", default="1,4,8")
    parser.add_argument("--batch-sizes", default="16,256")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Write a new versioned report file")
    args = parser.parse_args(argv)
    try:
        if args.samples_jsonl:
            samples = [(row["category"], row["text"]) for line in args.samples_jsonl.read_text(encoding="utf-8").splitlines()
                       if line.strip() for row in [json.loads(line)]]
        else:
            samples = list(BUILTIN_SLICES)
        tokenizer = get_tokenizer(args.tokenizer_dir, expected_sha256=args.tokenizer_sha256)
        report = benchmark(tokenizer, samples, context_tokens=args.context_tokens,
                           threads=_grid(args.threads), batch_sizes=_grid(args.batch_sizes), repeats=args.repeats)
        report["sample_provenance"] = str(args.samples_jsonl.resolve()) if args.samples_jsonl else "builtin_probe_v1"
        report["tokenizer"] = tokenizer_artifact_info(tokenizer)
        serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(serialized)
        print(serialized, end="")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
