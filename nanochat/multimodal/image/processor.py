"""RGB normalization shared with the native visual prompt path."""

from nanochat.vision import load_image


def process_image(source, size=32):
    if type(size) is not int or not 1 <= size <= 1024:
        raise ValueError("Image size must be an integer in [1,1024]")
    return load_image(source, size)
