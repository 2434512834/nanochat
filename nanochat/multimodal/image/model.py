"""Use nanochat's native spatial tokens without constructing a language model."""

from types import SimpleNamespace

from nanochat.vision import VisionEncoder


class Encoder(VisionEncoder):
    def __init__(self, width=32, size=32, patch_size=8):
        if (
            type(width) is not int
            or not 4 <= width <= 1024
            or width % 4
            or type(size) is not int
            or not 1 <= size <= 1024
            or type(patch_size) is not int
            or not 1 <= patch_size <= min(64, size)
            or size % patch_size
            or size // patch_size > 32
        ):
            raise ValueError("Invalid width, patch size or grid size")
        super().__init__(
            SimpleNamespace(vision_image_size=size, vision_patch_size=patch_size, n_head=4, n_embd=width)
        )
        self.width = width
        self.reset_parameters()
