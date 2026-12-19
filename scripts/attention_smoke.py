"""Synthetic, matched-token CPU convergence checks. Not a language benchmark."""
import json
from pathlib import Path

import torch

from nanochat.attention import BUDGETED, VARIANTS
from nanochat.gpt import GPT, GPTConfig
from scripts.scaling_law import plan
from scripts.training_cli import base_parser


def main():
    torch.set_num_threads(2)
    spec = json.loads((Path(__file__).parents[1]/"runs/attention_ablation.json").read_text())
    gen = torch.Generator().manual_seed(731)

    def batch():
        first = torch.randint(64, (4, 1), generator=gen)
        stride = torch.randint(1, 5, (4, 1), generator=gen)
        seq = (first + stride * torch.arange(49)) % 64
        return seq[:, :-1], seq[:, 1:]

    train = [batch() for _ in range(32)]
    val = [batch() for _ in range(4)]
    for name, flags in plan(spec, ablation=True):
        a = base_parser().parse_args(flags)
        attn = a.attention
        torch.manual_seed(42)
        cfg = GPTConfig(sequence_len=48, vocab_size=64, n_layer=4, n_head=4, n_embd=64,
                        n_kv_head=2 if attn == "gqa-2" else 4, window_pattern=a.window_pattern,
                        short_window=16 if name == "local" else None,
                        use_mla=attn == "mla", dsa_top_k=8 if attn == "dsa" else None,
                        qsa_budget=8 if attn == "gdn+qsa" else None,
                        sparse_budget=4 if attn in BUDGETED else 128,
                        attention_variant=attn if attn in VARIANTS else None, compute_dtype="float32")
        model = GPT(cfg)
        model.init_weights()
        model.configure_attention_backend("cpu", "auto")
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)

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
                              initial=start, final=validation(), tokens=6144), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
