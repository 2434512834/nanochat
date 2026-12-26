"""Spatial patch pooling followed by audio-conditioned temporal recurrence."""

import torch
from torch import nn

from ..image.model import Encoder as ImageEncoder


class Encoder(nn.Module):
    def __init__(self, width=32, size=32, patch_size=8, max_frames=16):
        super().__init__()
        if (
            type(max_frames) is not int
            or not 2 <= max_frames <= 256
            or type(size) is not int
            or not 1 <= size <= 256
        ):
            raise ValueError("max_frames must be in [2,256] and size in [1,256]")
        self.width = width
        self.max_frames = max_frames
        self.image = ImageEncoder(width, size, patch_size)
        self.audio = nn.Linear(64, width, bias=False)
        self.temporal = nn.GRU(width * 2, width, batch_first=True)

    def forward(self, x, audio=None):
        if x.ndim != 5 or not 2 <= x.size(1) <= self.max_frames:
            raise ValueError("Expected a bounded [batch, frames, 3, size, size] clip")
        images = self.image(x.flatten(0, 1)).mean(1).reshape(*x.shape[:2], self.width)
        if audio is not None and audio.shape != (*x.shape[:2], 64):
            raise ValueError("Audio must align to the selected frames")
        sound = self.audio(audio) if audio is not None else torch.zeros_like(images)
        return self.temporal(torch.cat((images, sound), -1))[0]
