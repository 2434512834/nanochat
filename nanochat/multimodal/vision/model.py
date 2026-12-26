"""Condition each spatial token on the complete question for chart and visual QA."""

import torch
from torch import nn

from ..image.model import Encoder as ImageEncoder


class Encoder(nn.Module):
    def __init__(self, width=32, size=32, patch_size=8):
        super().__init__()
        self.image = ImageEncoder(width, size, patch_size)
        self.width = width
        self.bytes = nn.Embedding(257, width, padding_idx=0)
        self.question = nn.GRU(width, width, batch_first=True)
        self.condition = nn.Linear(width, 2 * width)

    def forward(self, x, question=None):
        patches = self.image(x)
        if question is None:
            return patches
        if (
            question.ndim != 2
            or question.shape[0] != x.shape[0]
            or question.dtype != torch.long
            or not 1 <= question.size(1) <= 512
            or question.min() < 0
            or question.max() > 256
        ):
            raise ValueError("Expected UTF-8 bytes + 1 and right padding")
        mask = question.ne(0)
        if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Questions cannot be empty or contain internal padding")
        states, _ = self.question(self.bytes(question))
        last = states[torch.arange(len(x), device=x.device), mask.sum(1) - 1]
        scale, shift = self.condition(last).unsqueeze(1).chunk(2, -1)
        return patches * (scale.tanh() + 1) + shift
