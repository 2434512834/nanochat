"""Evaluate one frozen BASE checkpoint on a finite validation or test split."""

import argparse
import json
import math
from pathlib import Path

import torch

from eval.loss_eval import evaluate_bpb
from nanochat.checkpoint_manager import load_model_from_dir
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.tokenizer import get_token_bytes


def score_batches(model, batches, token_bytes, max_batches):
    """Reuse the project BPB evaluator and collect CE on the same forward calls."""
    device = model.get_device()
    nats = torch.zeros((), dtype=torch.float64, device=device)
    targets = torch.zeros((), dtype=torch.int64, device=device)
    forward = model.forward

    def counted_forward(inputs, labels=None, **kwargs):
        losses = forward(inputs, labels, **kwargs)
        valid = labels.reshape(-1) >= 0
        selected = losses.reshape(-1)[valid]
        if not bool(torch.isfinite(selected).all().item()):
            raise ValueError("BASE evaluation has NaN or Inf at a supervised target")
        nats.add_(selected.sum(dtype=torch.float64))
        targets.add_(valid.sum())
        return losses

    model.forward = counted_forward
    try:
        details = evaluate_bpb(model, batches, max_batches, token_bytes, return_details=True)
    finally:
        model.forward = forward
        if hasattr(batches, "close"):
            batches.close()
    if details["max_batches"] >= max_batches:
        raise ValueError("BASE evaluation reached max-batches before proving split exhaustion")
    count = int(targets.item())
    if count <= 0:
        raise ValueError("BASE evaluation has no supervised targets")
    cross_entropy = nats.item() / count
    return {
        **details,
        "valid_targets": count,
        "loss_nats_sum": nats.item(),
        "cross_entropy": cross_entropy,
        "perplexity": math.exp(cross_entropy),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step < 0 or args.batch_size < 1 or args.max_batches < 1:
        parser.error("step, batch size and max batches must be valid positive counts")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    device = torch.device(args.device)
    model, tokenizer, metadata = load_model_from_dir(
        args.checkpoint_root, device, "eval", model_tag=args.model_tag,
        step=args.step, attention_backend=args.attention_backend,
    )
    saved = metadata.get("user_config", {})
    context = model.config.sequence_len
    batches = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, args.batch_size, context, split=args.split, device=device,
        report_eval_stats=True, data_dir=str(args.dataset_path),
        independent_documents=metadata["training_policy"]["independent_documents"],
        buffer_size=saved.get("packing_buffer_size") or 1000,
        reject_cross_split_duplicates=True,
    )
    result = score_batches(model, batches, get_token_bytes(device, tokenizer=tokenizer), args.max_batches)
    result.update(split=args.split, model_tag=args.model_tag, step=args.step,
                  checkpoint_root=str(args.checkpoint_root), dataset_path=str(args.dataset_path),
                  attention_backend=args.attention_backend, context_length=context,
                  batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
