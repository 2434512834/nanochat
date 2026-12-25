"""Compare finite LCCC packing windows without starting training or changing defaults."""
import argparse
import hashlib
import json
from time import perf_counter

from nanochat.chat_protocol import render_complete_supervised_prefix
from nanochat.tokenizer import RustBPETokenizer
from scripts.chat_sft_core import ConversationPacker
from tasks.lccc import LCCC


def compare(rows, tokenizer, length, batch_size, buffers):
    eos = tokenizer.encode_special("<|assistant_end|>")
    capacity = length + 1
    baseline = None
    results = []
    for size in buffers:
        packer = ConversationPacker(
            rows, lambda c: render_complete_supervised_prefix(tokenizer, c, capacity, eos),
            tokenizer.get_bos_token_id(), capacity, batch_size, buffer_size=size, repeat=False,
        )
        seen = {}
        start = perf_counter()
        for batch in packer:
            for index, count in zip(batch.item_ids, batch.item_target_counts, strict=True):
                if index in seen:
                    raise RuntimeError(f"Duplicate document {index} in a finite epoch")
                seen[index] = count
        seconds = perf_counter() - start
        slots = packer.emitted_batches * batch_size * length
        if not slots or packer.input_tokens + packer.padding_input_tokens != slots:
            raise ValueError("No valid batches or inconsistent input accounting")
        if sum(seen.values()) != packer.supervised_targets:
            raise ValueError("Per-document target counts disagree with packed targets")
        coverage = (seen, packer.cropped_tokens, dict(packer.rejected))
        if baseline is None:
            baseline = coverage
        elif coverage != baseline:
            raise ValueError("Different retained samples, supervision counts, crops or rejections")
        results.append(dict(buffer=size, length=length, slots=slots, batches=packer.emitted_batches,
                            padding=packer.padding_input_tokens, padding_ratio=packer.padding_input_tokens / slots,
                            documents=len(seen), retention=len(seen) / len(rows), rejected=dict(packer.rejected),
                            cropped=packer.cropped_tokens, targets=packer.supervised_targets,
                            targets_per_slot=packer.supervised_targets / slots, pack_seconds=seconds,
                            coverage_sha256=hashlib.sha256(json.dumps(sorted(seen.items())).encode()).hexdigest()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("tokenizer")
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--buffers", type=int, nargs="+", default=[1, 8, 32, 100])
    args = parser.parse_args()
    dataset = LCCC(args.dataset, "train")
    if not 0 < args.rows <= len(dataset):
        parser.error("--rows must fit the train split")
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer, expected_sha256=args.sha256)
    rows = [dataset[i] for i in range(args.rows)]
    print(json.dumps([result for length in args.lengths
                      for result in compare(rows, tokenizer, length, args.batch_size, args.buffers)],
                     indent=2, allow_nan=False))
