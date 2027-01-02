"""Synthetic, matched-token CPU convergence checks. Not a language benchmark."""
import argparse
import json
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.attention.config import BLOCKS, PATTERNS
from nanochat.gpt import GPT
from scripts.model_scale import preview_model
from scripts.scaling_law import plan
from scripts.training_cli import base_parser


def smoke_config(args):
    """Use BASE's head layout and branch flags, with smaller active routing budgets."""
    args = argparse.Namespace(**vars(args))
    # Eight query heads keep GQA-4 distinct from MHA at reduced width.
    args.depth, args.aspect_ratio, args.head_dim, args.max_seq_len = 4, 16, 8, 48
    args.dsa_top_k, args.qsa_budget, args.sparse_budget = 8, 8, 4
    if args.attention in (*BLOCKS, *PATTERNS):
        args.attention_block_size = 4
    if args.short_window is not None or "S" in args.window_pattern.upper():
        args.short_window = 16
    return preview_model(args, 64, "float32").config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).parents[1] / "configs/model/attention/attention_ablation.json")
    parser.add_argument("--steps", type=int, default=32)
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(2)
    spec = json.loads(options.config.read_text(encoding="utf-8"))
    gen = torch.Generator().manual_seed(731)

    def batch():
        first = torch.randint(64, (4, 1), generator=gen)
        stride = torch.randint(1, 5, (4, 1), generator=gen)
        seq = (first + stride * torch.arange(49)) % 64
        return seq[:, :-1], seq[:, 1:]

    train = [batch() for _ in range(options.steps)]
    val = [batch() for _ in range(4)]
    training = base_parser()
    for name, flags in plan(spec, ablation=True):
        cfg = smoke_config(training.parse_args(flags))
        torch.manual_seed(42)
        model = GPT(cfg)
        model.init_weights()
        model.configure_attention_backend("cpu", "auto")
        optimizer = mixed_optimizer(model, lr=.003)

        @torch.no_grad()
        def validation():
            model.eval()
            result = torch.stack([model(x, targets=y) for x, y in val]).mean().item()
            model.train()
            return result

        start = validation()
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            model(x, targets=y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        print(json.dumps(dict(name=name, params=sum(p.numel() for p in model.parameters()),
                              initial=start, final=validation(), tokens=len(train) * train[0][0].numel()),
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
