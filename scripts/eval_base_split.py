"""Evaluate one frozen BASE checkpoint on a finite validation or test split."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from eval.loss_eval import evaluate_bpb
from data.parquet.quality import sha256_file
from nanochat.checkpoint_manager import load_model_from_dir
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.dataset import fingerprint_parquet_files, get_parquet_paths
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
        "split_exhausted": True,
        "valid_targets": count,
        "loss_nats_sum": nats.item(),
        "cross_entropy": cross_entropy,
        "perplexity": math.exp(cross_entropy),
    }


def frozen_split(dataset, split, metadata, *, require_bound=False):
    paths = get_parquet_paths(split, dataset)
    shards = [{"path": os.path.abspath(path), "sha256": sha256_file(path)} for path in paths]
    binding = (metadata.get("training_data_identity") or {}).get("shards")
    if binding is None:
        if require_bound:
            raise ValueError("Checkpoint has no bound dataset inventory")
    else:
        expected = [
            {"path": row["path"], "sha256": row["sha256"]} for row in binding if row["split"] == split
        ]
        if shards != expected:
            raise ValueError(f"{split} shards differ from the checkpoint inventory")
    digest = fingerprint_parquet_files(paths)
    if split == "val" and (expected_digest := metadata.get("validation_data_fingerprint")) is not None:
        if digest != expected_digest:
            raise ValueError("Validation shard bytes differ from the checkpoint protocol")
    return shards, digest


def publish_result(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(staged, output)
        finally:
            staged.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--checkpoint-id", help="Require the exact checkpoint identity")
    parser.add_argument("--require-final", action="store_true",
                        help="Require the formal Base release and its bound dataset inventory")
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
        checkpoint_id=args.checkpoint_id, purpose="inference" if args.require_final else "evaluate",
    )
    inventory, fingerprint = frozen_split(args.dataset_path, args.split, metadata, require_bound=args.require_final)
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
    if frozen_split(args.dataset_path, args.split, metadata, require_bound=args.require_final) != (inventory, fingerprint):
        raise ValueError("Evaluation split changed during scoring")
    result.update(split=args.split, model_tag=args.model_tag, step=args.step,
                  protocol="base-full-split-v1", checkpoint_id=metadata["checkpoint_id"],
                  tokenizer_sha256=metadata["tokenizer"]["sha256"], split_shards=inventory,
                  data_fingerprint_sha256=fingerprint,
                  checkpoint_root=str(args.checkpoint_root), dataset_path=str(args.dataset_path),
                  attention_backend=model.attention_backend, context_length=context,
                  batch_size=args.batch_size)
    publish_result(args.output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
