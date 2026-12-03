"""Precompute frozen reference logprobs for local DPO preference data."""

from __future__ import annotations

import argparse
import os

import torch

from nanochat.runtime.checkpoint_manager import (
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    load_model,
    parse_checkpoint_step,
)
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init, print0
from nanochat.data_quality.data_integrity import local_data_content_identity
from nanochat.post_training.dpo_reference_cache import build_cache_payload
from tasks.eval_artifacts import atomic_write_json
from nanochat.runtime.paths import get_base_dir
from nanochat.post_training.preference import build_preference_batch, sequence_logps
from tasks.preference import LocalPreferenceDataset


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-source", default="sft", choices=["base", "mid", "sft", "dpo", "rl"]
    )
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--model-step", type=parse_checkpoint_step, default=None)
    parser.add_argument("--device-type", default="", choices=["", "cuda", "cpu", "mps"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--preference-data", required=True, help="local JSON/JSONL/dir preference-pair data"
    )
    parser.add_argument(
        "--preference-format",
        default="auto",
        choices=["auto", "messages", "prompt", "prompt_completion"],
    )
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--allow-response-truncation", action="store_true")
    parser.add_argument("--length-normalize", action="store_true")
    parser.add_argument(
        "--loss-impl",
        default="valid_only",
        choices=["valid_only", "chunked_valid_only", "liger_fused"],
    )
    parser.add_argument("--loss-chunk-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", default="auto")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.loss_chunk_size < 1:
        parser.error("--loss-chunk-size must be positive")
    if args.max_seq_len is not None and args.max_seq_len < 4:
        parser.error("--max-seq-len must be >= 4")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, _local_rank, ddp_world_size, device = compute_init(device_type, seed=args.seed)
    if ddp or ddp_world_size != 1 or ddp_rank != 0:
        parser.error("precompute_dpo_reference is single-process; launch it without torchrun")
    try:
        model, tokenizer, meta = load_model(
            args.model_source,
            device,
            phase="eval",
            model_tag=args.model_tag,
            step=args.model_step,
            optimize_for_inference=True,
        )
        model.eval()
        max_seq_len = args.max_seq_len or model.config.sequence_len
        dataset = LocalPreferenceDataset(args.preference_data, fmt=args.preference_format)
        rows = []
        with torch.no_grad():
            for start in range(0, len(dataset), args.batch_size):
                stop = min(start + args.batch_size, len(dataset))
                indices = list(range(start, stop))
                examples = [dataset[index] for index in indices]
                batch = build_preference_batch(
                    tokenizer,
                    examples,
                    max_seq_len=max_seq_len,
                    device=device,
                    allow_response_truncation=args.allow_response_truncation,
                )
                chosen_logps = (
                    sequence_logps(
                        model,
                        batch.chosen_inputs,
                        batch.chosen_targets,
                        length_normalize=args.length_normalize,
                        loss_impl=args.loss_impl,
                        loss_chunk_size=args.loss_chunk_size,
                    )
                    .detach()
                    .cpu()
                    .tolist()
                )
                rejected_logps = (
                    sequence_logps(
                        model,
                        batch.rejected_inputs,
                        batch.rejected_targets,
                        length_normalize=args.length_normalize,
                        loss_impl=args.loss_impl,
                        loss_chunk_size=args.loss_chunk_size,
                    )
                    .detach()
                    .cpu()
                    .tolist()
                )
                if batch.example_fingerprints is None:
                    raise RuntimeError("DPO batch is missing example fingerprints")
                for offset, index in enumerate(indices):
                    rows.append(
                        {
                            "index": index,
                            "fingerprint": batch.example_fingerprints[offset],
                            "chosen_logp": float(chosen_logps[offset]),
                            "rejected_logp": float(rejected_logps[offset]),
                            "chosen_token_count": int(batch.chosen_token_counts[offset].item()),
                            "rejected_token_count": int(batch.rejected_token_counts[offset].item()),
                            "truncated_response_count": int(
                                batch.truncated_response_counts[offset].item()
                            ),
                        }
                    )
                print0(f"Cached reference logps: {stop}/{len(dataset)}")
        payload = build_cache_payload(
            reference_checkpoint=meta[RESOLVED_CHECKPOINT_KEY],
            tokenizer_fingerprint=meta[TOKENIZER_FINGERPRINT_KEY],
            preference_data_identity=local_data_content_identity(args.preference_data),
            preference_format=args.preference_format,
            max_seq_len=max_seq_len,
            allow_response_truncation=args.allow_response_truncation,
            length_normalize=args.length_normalize,
            loss_impl=args.loss_impl,
            loss_chunk_size=args.loss_chunk_size,
            rows=rows,
        )
        output = args.output
        if output == "auto":
            output = os.path.join(get_base_dir(), "dpo_reference_cache", "reference_logprobs.json")
        atomic_write_json(output, payload, pretty=args.pretty, overwrite=args.overwrite)
        print0(f"DPO reference logprob cache written to: {output}")
    finally:
        compute_cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
