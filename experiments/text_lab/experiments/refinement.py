"""Standalone, token-local bottleneck for the synthetic binding study only."""
import torch
from torch import nn
from torch.nn import functional as F

from nanochat.gpt import Block, GPT, Linear, norm


class TokenRefinement(nn.Module):
    def __init__(self, width, dim, steps, activation):
        super().__init__()
        self.down = Linear(width, dim, bias=False)
        self.up = Linear(dim, width, bias=False)
        self.steps = steps
        self.activation = activation

    def reset_parameters(self):
        bound = (3.0 / self.down.in_features) ** 0.5 * 0.4
        nn.init.uniform_(self.down.weight, -bound, bound)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        for _ in range(self.steps):
            h = self.down(norm(x))
            if self.activation == "silu":
                h = F.silu(h)
            x = x + self.up(h) * (1.0 / self.steps)
        return x


class RefinedBlock(Block):
    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        if isinstance(result, tuple):
            x, balance, z_loss = result
            return self.refine(x), balance, z_loss
        return self.refine(result)


class RefinedGPT(GPT):
    block_type = RefinedBlock

    def __init__(self, config, *, ffn_refine_dim, ffn_refine_steps=1, ffn_refine_activation="silu"):
        if any(type(n) is not int or n < 1 for n in (ffn_refine_dim, ffn_refine_steps)):
            raise ValueError("Expected positive integer bottleneck width and step count")
        if ffn_refine_activation not in ("silu", "identity"):
            raise ValueError("Unknown refinement activation")
        if (config.text_profile != "native" or config.experts or config.mx_qat or config.vision_image_size
                or config.use_mla or config.dsa_top_k or config.qsa_budget or config.attention_variant):
            raise ValueError("Refinement requires native dense GQA/MHA")
        super().__init__(config)
        for block in self.transformer.h:
            block.refine = TokenRefinement(config.n_embd, ffn_refine_dim, ffn_refine_steps, ffn_refine_activation)

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        for block in self.transformer.h:
            block.refine.reset_parameters()

    def num_matmul_params(self):
        # Each shared matrix is already counted once in the base estimate.
        return super().num_matmul_params() + sum(
            (b.refine.steps - 1) * sum(p.numel() for p in b.refine.parameters())
            for b in self.transformer.h
        )
