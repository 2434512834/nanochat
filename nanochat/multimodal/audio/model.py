"""Bidirectional temporal encoder for non-streaming sound classification and CTC."""

from torch import nn


class Encoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        if type(width) is not int or not 2 <= width <= 1024 or width % 2:
            raise ValueError("Audio width must be an even integer in [2,1024]")
        self.width = width
        self.encoder = nn.GRU(64, width // 2, batch_first=True, bidirectional=True)

    def forward(self, x):
        if x.ndim != 3 or x.size(-1) != 64 or not x.size(1):
            raise ValueError("Expected [batch, time, 64] spectral features")
        return self.encoder(x)[0]
