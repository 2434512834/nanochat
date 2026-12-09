"""Measure teacher-forced cross-entropy by ChatML region on local SFT data."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

from nanochat.fingerprints import canonical_json_bytes
from nanochat.protocol.chatml import CHAT_SUPERVISED_REGIONS, CHAT_TARGET_REGIONS
from nanochat.report_artifacts import atomic_write_json
from nanochat.runtime.checkpoint_identity import RESOLVED_CHECKPOINT_KEY, TOKENIZER_FINGERPRINT_KEY
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from tasks.local_sft import LocalSFT


def _score_supervised_tokens(model, inputs, targets, chunk_size):
    valid = targets >= 0
    hidden = model.hidden_states(inputs)[valid]
    labels = targets[valid]
    losses = []
    hits = []
    for rows, target_ids in zip(hidden.split(chunk_size), labels.split(chunk_size), strict=True):
        logits = model.lm_head(rows)[:, :model.config.vocab_size].float()
        losses.append(F.cross_entropy(logits, target_ids, reduction="none"))
        hits.append(logits.argmax(dim=-1) == target_ids)
    return torch.cat(losses).tolist(), torch.cat(hits).tolist()


@torch.inference_mode()
def evaluate_regions(
    model, tokenizer, dataset, *, max_seq_len, limit, token_accuracy=False, chunk_size=1024,
):
    if chunk_size < 1:
        raise ValueError("region loss chunk size must be positive")
    target_counts = Counter()
    supervised_counts = Counter()
    example_counts = Counter()
    correct_counts = Counter()
    loss_sums = defaultdict(float)
    rendered_digest = hashlib.sha256()
    evaluated = min(len(dataset), limit)
    device = model.get_device()
    for index in range(evaluated):
        ids, mask, regions = tokenizer.render_conversation(
            dataset[index], max_tokens=max_seq_len + 1, include_regions=True,
        )
        if not any(mask[1:]):
            raise ValueError(f"SFT example {index} has no supervised targets")
        rendered_digest.update(canonical_json_bytes([ids, mask, regions]))
        rendered_digest.update(b"\n")
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor(
            [[token if supervised else -1 for token, supervised in zip(
                ids[1:], mask[1:], strict=True,
            )]], dtype=torch.long, device=device,
        )
        target_counts.update(regions[1:])
        supervised_regions = [region for region, keep in zip(regions[1:], mask[1:], strict=True) if keep]
        supervised_counts.update(supervised_regions)
        example_counts.update(set(supervised_regions))
        if token_accuracy:
            losses, hits = _score_supervised_tokens(model, x, y, chunk_size)
            for region, hit in zip(supervised_regions, hits, strict=True):
                correct_counts[region] += hit
        else:
            all_losses = model(
                x, y, loss_reduction="none", loss_impl="chunked_valid_only", loss_chunk_size=chunk_size,
            )
            losses = all_losses.reshape_as(y)[y >= 0].tolist()
        for region, loss in zip(supervised_regions, losses, strict=True):
            if not math.isfinite(loss):
                raise FloatingPointError(f"non-finite SFT loss on example {index}, region {region}")
            loss_sums[region] += loss
    count = supervised_counts.total()
    return {
        "examples": evaluated,
        "supervised_tokens": count,
        "loss_sum": sum(loss_sums.values()),
        "mean_loss": sum(loss_sums.values()) / count if count else None,
        "rendered_data_fingerprint": "sha256:" + rendered_digest.hexdigest(),
        "regions": {
            region: {
                "supervised": region in CHAT_SUPERVISED_REGIONS,
                "target_tokens": target_counts[region],
                "supervised_tokens": supervised_counts[region],
                "supervised_examples": example_counts[region],
                "loss_sum": loss_sums[region],
                "token_accuracy": (
                    correct_counts[region] / supervised_counts[region]
                    if token_accuracy and supervised_counts[region] else None
                ),
                "mean_loss": (
                    loss_sums[region] / supervised_counts[region]
                    if supervised_counts[region] else None
                ),
            }
            for region in sorted(CHAT_TARGET_REGIONS - {"prefill"})
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="local SFT file")
    parser.add_argument("--model-source", choices=("base", "mid", "sft", "dpo", "rl"), default="sft")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--model-step", required=True, type=parse_checkpoint_step)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--token-accuracy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.limit < 1 or args.chunk_size < 1 or (args.max_seq_len is not None and args.max_seq_len < 1):
        parser.error("--limit, --chunk-size and --max-seq-len must be positive")
    model, tokenizer, metadata = load_model(
        args.model_source, torch.device("cpu"), phase="eval",
        model_tag=args.model_tag, step=args.model_step,
    )
    max_seq_len = args.max_seq_len or model.config.sequence_len
    if max_seq_len > model.config.sequence_len:
        parser.error("--max-seq-len exceeds the model context")
    report = evaluate_regions(
        model, tokenizer, LocalSFT(args.data), max_seq_len=max_seq_len, limit=args.limit,
        token_accuracy=args.token_accuracy, chunk_size=args.chunk_size,
    )
    report.update(
        model_source=args.model_source, model_tag=args.model_tag,
        model_step=metadata["step"], data=args.data, max_seq_len=max_seq_len,
        checkpoint=metadata.get(RESOLVED_CHECKPOINT_KEY),
        tokenizer_fingerprint=metadata.get(TOKENIZER_FINGERPRINT_KEY),
    )
    if args.output:
        atomic_write_json(args.output, report, pretty=True)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
