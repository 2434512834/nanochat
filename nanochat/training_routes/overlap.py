"""Exact contiguous token overlap across CPT documents, before chunking."""
from array import array
from hashlib import blake2b


class ValidationOverlap:
    def __init__(self, width):
        if width < 2:
            raise ValueError("Overlap width must be at least two tokens")
        self.width = width
        self.held_out = set()

    def fingerprints(self, tokens):
        view = memoryview(array("I", tokens))
        for index in range(len(tokens) - self.width + 1):
            yield blake2b(view[index:index + self.width], digest_size=16).digest()

    def check(self, tokens, validation):
        if validation:
            self.held_out.update(self.fingerprints(tokens))
        elif any(key in self.held_out for key in self.fingerprints(tokens)):
            raise ValueError(f"Validation leakage: shared span of {self.width} tokens")
