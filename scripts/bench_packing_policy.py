"""Paired finite-pass BASE packing benchmark on one admitted real dataset."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.tokenizer import RustBPETokenizer


def pass_once(tokenizer, data, cache, policy, sequence_len, buffer_size):
    start = perf_counter()
    totals = dict(batches=0, source_body_tokens_accepted=0, document_body_tokens=0,
                  supervised_tokens=0, padding_tokens=0, documents_started=0)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 1, sequence_len, "train", device="cpu", data_dir=data,
        tokenizer_batch_size=buffer_size, buffer_size=buffer_size,
        packing_policy=policy, independent_documents=True, finite=True,
        tokenized_cache_dir=cache,
    )
    try:
        for _, targets, state, _ in loader:
            metrics = state["batch_metrics"]
            totals["batches"] += 1
            for key in totals.keys() - {"batches"}:
                totals[key] += metrics[key]
            if targets.ne(-1).sum().item() != metrics["supervised_tokens"]:
                raise ValueError("Target mask differs from the supervised-token counter")
    finally:
        loader.close()
    totals["seconds"] = perf_counter() - start
    totals["effective_tokens_per_second"] = totals["supervised_tokens"] / totals["seconds"]
    totals["padding_fraction"] = totals["padding_tokens"] / (totals["batches"] * (sequence_len + 1))
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-len", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.sequence_len < 1 or args.buffer_size < 1 or args.repeats < 3:
        parser.error("sequence length and buffer size must be positive; at least three repeats required")
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir)
    report = dict(dataset_path=str(args.dataset_path.resolve()),
                  sequence_len=args.sequence_len, buffer_size=args.buffer_size,
                  repeats=args.repeats, mode="finite CPU packing with warm persistent token cache",
                  policies={})
    for policy in ("fifo_bestfit", "obfd"):
        warm = pass_once(tokenizer, args.dataset_path, args.cache_dir, policy,
                         args.sequence_len, args.buffer_size)
        runs = [pass_once(tokenizer, args.dataset_path, args.cache_dir, policy,
                          args.sequence_len, args.buffer_size) for _ in range(args.repeats)]
        identities = {(run["source_body_tokens_accepted"], run["document_body_tokens"],
                       run["supervised_tokens"], run["documents_started"]) for run in [warm, *runs]}
        if len(identities) != 1:
            raise ValueError(f"{policy} does not replay a stable finite data pass")
        report["policies"][policy] = dict(warm=warm, runs=runs,
            median_seconds=median(run["seconds"] for run in runs),
            median_effective_tokens_per_second=median(run["effective_tokens_per_second"] for run in runs),
            median_padding_fraction=median(run["padding_fraction"] for run in runs))
    left, right = report["policies"].values()
    for key in ("source_body_tokens_accepted", "document_body_tokens",
                "supervised_tokens", "documents_started"):
        if left["warm"][key] != right["warm"][key]:
            raise ValueError(f"Packing policies disagree on finite data coverage: {key}")
    report["effective_throughput_ratio_obfd_over_fifo"] = (
        right["median_effective_tokens_per_second"] / left["median_effective_tokens_per_second"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
