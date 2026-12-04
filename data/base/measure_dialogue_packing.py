"""Measure actual BASE loader utilization on already published Parquet."""

import argparse
from pathlib import Path

from nanochat.fingerprints import sha256_file
from nanochat.report_artifacts import atomic_write_json


def measure(loader, batches):
    targets = masked = 0
    for _ in range(batches):
        _, labels, state = next(loader)
        targets += labels.numel()
        masked += int((labels == -1).sum().item())
    loaded = state["loaded_tokens"]
    return {
        "batches": batches, "targets": targets, "masked_targets": masked,
        "effective_targets": targets - masked, "effective_target_ratio": (targets - masked) / targets,
        "padding_tokens": 0, "loaded_tokens": loaded,
        "cropped_tokens": state["cropped_tokens"],
        "inserted_bos_tokens": state["inserted_bos_tokens"],
        "cropped_to_loaded_ratio": state["cropped_tokens"] / loaded if loaded else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, action="append", required=True)
    parser.add_argument("--weight", type=int, action="append")
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--buffer-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop-policy", choices=("shortest", "carry_remainder"), default="carry_remainder")
    args = parser.parse_args(argv)
    if args.batches < 1 or (args.weight and len(args.weight) != len(args.parquet)):
        parser.error("--batches must be positive and weights must match the number of Parquet paths")
    from nanochat.data_loaders.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

    tokenizer, _ = load_tokenizer_from_dir(args.tokenizer_dir)
    paths = [path.resolve(strict=True) for path in args.parquet]
    weights = args.weight or [1] * len(paths)
    digests = [sha256_file(path) for path in paths]
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, args.batch_size, args.sequence_length, args.split, device="cpu",
        parquet_paths=paths, parquet_path_weights=weights,
        buffer_size=args.buffer_size, crop_policy=args.crop_policy,
        data_order_seed=args.seed,
    )
    try:
        report = measure(loader, args.batches)
    finally:
        loader.close()
    if digests != [sha256_file(path) for path in paths]:
        raise ValueError("packing inputs changed during measurement")
    report.update(schema="nanochat.base_packing_measurement.v1", split=args.split, seed=args.seed,
                  inputs=[{"path": str(path), "sha256": "sha256:" + digest, "weight": weight}
                          for path, digest, weight in zip(paths, digests, weights, strict=True)],
                  tokenizer_fingerprint=tokenizer.semantic_fingerprint,
                  sequence_length=args.sequence_length, batch_size=args.batch_size, buffer_size=args.buffer_size,
                  crop_policy=args.crop_policy, scope="actual loader batches; loaded tokens include buffered tokens")
    atomic_write_json(args.output, report, pretty=True)


if __name__ == "__main__":
    main()
