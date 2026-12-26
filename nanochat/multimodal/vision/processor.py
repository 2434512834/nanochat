"""Preserve arbitrary Chinese and mixed-script questions without a text tokenizer."""

import torch

from ..image.processor import process_image


def process_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty question is required")
    encoded = question.encode("utf-8")
    if len(encoded) > 512:
        raise ValueError("Question exceeds 512 UTF-8 bytes")
    return torch.tensor([b + 1 for b in encoded], dtype=torch.long)


def process_pair(image, question, size=32):
    return process_image(image, size), process_question(question)
