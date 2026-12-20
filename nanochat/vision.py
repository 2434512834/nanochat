"""Image patch encoding and prompt construction for native nanochat models."""

import torch
from torch import nn
from torch.nn import functional as F

from nanochat.attention_common import Linear


class VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.size = config.vision_image_size
        self.patch_size = config.vision_patch_size
        self.patch_count = (self.size // self.patch_size) ** 2
        self.heads = config.n_head
        width = config.n_embd
        self.patch = Linear(3 * self.patch_size ** 2, width, bias=False)
        self.positions = nn.Embedding(self.patch_count, width)
        self.qkv = Linear(width, 3 * width, bias=False)
        self.output = Linear(width, width, bias=False)
        self.project = Linear(width, width, bias=False)

    def projection_parameters(self):
        return (parameter for layer in (self.patch, self.qkv, self.output, self.project)
                for parameter in layer.parameters())

    def reset_parameters(self):
        for layer in (self.patch, self.qkv, self.output, self.project):
            layer.reset_parameters()
        nn.init.normal_(self.positions.weight, std=.02)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1:] != (3, self.size, self.size):
            raise ValueError(f"Expected RGB images of shape [batch, 3, {self.size}, {self.size}]")
        patch = self.patch_size
        patches = images.unfold(2, patch, patch).unfold(3, patch, patch)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(images.size(0), self.patch_count, -1)
        x = self.patch(patches) + self.positions.weight.to(images.dtype)
        shape = (x.size(-1),)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for t in self.qkv(F.rms_norm(x, shape)).chunk(3, dim=-1))
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        return self.project(F.rms_norm(x + self.output(attended), shape))


def image_prompt(tokens, tokenizer, patch_count):
    if not tokens or tokens[0] != tokenizer.get_bos_token_id():
        raise ValueError("An image prompt must start with BOS")
    placeholder = tokenizer.encode_special("<|user_start|>")
    return [tokens[0], *([placeholder] * patch_count), *tokens[1:]]


def load_image(path, size):
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Install Pillow to read image files") from exc
    import numpy as np

    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image = ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(image, copy=True))
    return pixels.permute(2, 0, 1).float().div_(127.5).sub_(1.)
