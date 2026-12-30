"""Overfit one admitted BASE batch using the production GPT forward path."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.dataset_isolation import local_audit_snapshot
from nanochat.gpt import GPT
from nanochat.model_config import GPTConfig
from nanochat.tokenizer import RustBPETokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--isolation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.steps < 1:
        parser.error("--steps must be positive")

    report = json.loads(args.isolation_report.read_text(encoding="utf-8"))
    if not report.get("passed") or not report.get("complete"):
        parser.error("A complete split-isolation report is required")
    snapshot = local_audit_snapshot(report, str(args.dataset_path))
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(47)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(47)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 2, 128, split="train", device=device, data_dir=str(args.dataset_path),
        shuffle_seed=43, independent_documents=True, buffer_size=1000,
        reject_cross_split_duplicates=True, isolation_snapshot=snapshot,
        tokenized_cache_dir=None, track_packed_refs=True,
    )
    try:
        inputs, targets, _, document_ids = next(loader)
    finally:
        loader.close()
    valid_targets = int((targets >= 0).sum().item())
    if valid_targets < 1:
        raise ValueError("No supervised targets")

    config = GPTConfig(sequence_len=128, vocab_size=tokenizer.get_vocab_size(),
                       n_layer=2, n_head=2, n_kv_head=2, n_embd=128,
                       ffn_hidden_dim=384, text_profile="plain", compute_dtype="float32")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    backend = model.configure_attention_backend(device, "sdpa")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0)
    losses = []
    gradient_finite = True
    model.train()
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, targets, document_ids=document_ids)
        if not bool(torch.isfinite(loss).all().item()):
            raise ValueError("Nonfinite overfit loss")
        losses.append(float(loss.item()))
        loss.backward()
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
               for p in model.parameters()):
            gradient_finite = False
            raise ValueError("Nonfinite overfit gradient")
        optimizer.step()
    result = {
        "source": "one audited real-text train batch",
        "dataset_path": str(args.dataset_path),
        "device": str(device), "attention_backend": backend,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "batch_shape": list(inputs.shape), "valid_targets": valid_targets,
        "steps": args.steps, "learning_rate": 3e-3, "gradient_finite": gradient_finite,
        "first_loss": losses[0], "last_loss": losses[-1],
        "losses": losses, "loss_decreased": losses[-1] < losses[0],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not result["loss_decreased"]:
        raise ValueError("Fixed real-data batch did not show learning")
    print(json.dumps({key: value for key, value in result.items() if key != "losses"}))


if __name__ == "__main__":
    main()
