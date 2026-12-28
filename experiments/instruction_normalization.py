"""Train a small native GPT on local triples and publish a model-only evaluation checkpoint."""

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from data.zh_skills.instruction_normalization import broad_dataset, dataset
from nanochat.chat_protocol import chat_protocol_record
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.reasoning.instruction_normalization import supervision_rows
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_routes.admission import parse_training_row


def train(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new experiment checkpoint directory: {args.output}")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    source = broad_dataset if args.broad else dataset
    triples = source()[0] if args.annotations is None else [
        parse_training_row(line) for line in args.annotations.read_text(encoding="utf8").splitlines()]
    if not triples or args.steps < 1:
        raise ValueError("Training requires annotations and a positive step count")
    rows = [row for triple in triples for row in supervision_rows(triple)]
    # Train the tokenizer only on training characters. This deliberately keeps payload boundaries simple.
    chars = sorted({c for row in triples for text in row.values() for c in text})
    tok = RustBPETokenizer.train_from_iterator(iter(chars * 20), 360).with_instruction_tokens()
    cfg = GPTConfig(sequence_len=192, vocab_size=tok.get_vocab_size(), n_layer=3, n_embd=96,
                    n_head=3, n_kv_head=1, compute_dtype="float32", text_profile="plain")
    model = GPT(cfg).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    optim = mixed_optimizer(model, lr=.002)
    encoded = [tok.render_conversation(row) for row in rows]
    width = max(len(ids) for ids, _ in encoded) - 1
    if width > cfg.sequence_len:
        raise ValueError("A training row exceeds the model context")
    inputs = torch.full((len(rows), width), tok.get_bos_token_id(), dtype=torch.long)
    labels = torch.full_like(inputs, -1)
    for i, (ids, mask) in enumerate(encoded):
        inputs[i, :len(ids)-1] = torch.tensor(ids[:-1])
        labels[i, :len(ids)-1] = torch.tensor([token if keep else -1 for token, keep in zip(ids[1:], mask[1:])])
    inputs, labels = inputs.to(device), labels.to(device)
    losses = []
    initial = model.transformer.wte.weight.detach().clone()
    for step in range(args.steps):
        # Each sampled annotation contributes one example to each phase.
        indices = [2*i+p for i in rng.choices(range(len(triples)), k=24) for p in (0, 1)]
        if args.annotations is None:
            indices[:4] = [2*i+p for i in rng.choices(range(48), k=2) for p in (0, 1)]
        idx = torch.tensor(indices, device=device)
        targets = labels[idx]
        per_token = model(inputs[idx], targets=targets, loss_reduction="none").view_as(targets)
        counts = targets.ne(-1).sum(1)
        means = (per_token.sum(1) / counts).view(-1, 2).mean(0)
        optim.zero_grad(set_to_none=True)
        means.mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if args.broad and step >= args.steps // 2:
            for group in optim.param_groups:
                group["lr"] = .00015 + .00185 * 2 * (1 - (step+1)/args.steps)
        optim.step()
        if step % 100 == 0 or step == args.steps - 1:
            losses.append(dict(step=step+1, understanding_loss=means[0].item(), execution_loss=means[1].item(),
                               grad_norm=norm.item()))
            print(losses[-1], flush=True)
    change = (model.transformer.wte.weight.detach()-initial).abs().max().item()
    meta = dict(bind_model_config(cfg), step=args.steps, chat_protocol=chat_protocol_record(),
                isn_experiment=dict(seed=args.seed, rows=len(rows), losses=losses, max_embedding_update=change,
                                    corpus="custom" if args.annotations else "broad" if args.broad else "baseline"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        checkpoint = Path(stage) / "checkpoint"
        save_checkpoint(checkpoint, args.steps, model.state_dict(), None, meta, tokenizer=tok)
        if args.output.exists():
            raise FileExistsError(args.output)
        checkpoint.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--annotations", type=Path, help="UTF-8 JSONL with input, understanding, answer")
    source.add_argument("--broad", action="store_true", help="Use the larger, separately partitioned copy experiment")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=745)
    train(parser.parse_args())
