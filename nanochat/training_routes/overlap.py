"""Exact contiguous token overlap across CPT documents, before chunking."""
from array import array
from hashlib import blake2b
from zlib import crc32


# Buffer at most this many validation tokens before building the index. If
# both sides are small, avoid both the second scan and the large allocation.
_INDEX_THRESHOLD = 16_384
_SMALL_INDEX_BYTES = 16 * 1024
_INDEX_BYTES = 2 * 1024 * 1024


class ValidationOverlap:
    def __init__(self, width):
        if width < 2:
            raise ValueError("Overlap width must be at least two tokens")
        self.width = width
        self.held_out = set()
        self._bits = None
        self._pending = []
        self._pending_tokens = 0
        self._train_windows = 0

    def fingerprints(self, tokens):
        yield from self._keys(memoryview(array("I", tokens)))

    def _keys(self, view):
        for index in range(len(view) - self.width + 1):
            yield blake2b(view[index:index + self.width], digest_size=16).digest()

    def _index(self, view):
        # CRC collisions only add candidates. Every acceptance decision uses
        # the same full-window keys as the unfiltered scan.
        size = self.width // 2
        bits = self._bits
        mask = len(bits) * 8 - 1
        for start in range(len(view) - size + 1):
            slot = crc32(view[start:start + size]) & mask
            bits[slot >> 3] |= 1 << (slot & 7)

    def _activate(self):
        # Small validation sets with lots of training data need fewer bits.
        large = self._pending_tokens >= _INDEX_THRESHOLD
        self._bits = bytearray(_INDEX_BYTES if large else _SMALL_INDEX_BYTES)
        for document in self._pending:
            self._index(document)
        self._pending.clear()
        self._pending_tokens = 0

    def _candidates(self, view):
        size = self.width // 2
        step = self.width - size + 1
        count = len(view) - self.width + 1
        if count < step:
            yield from self._keys(view)
            return
        if self._bits is None and self._pending:
            self._train_windows += count
            if self._train_windows >= _INDEX_THRESHOLD:
                self._activate()
        bits = self._bits
        if bits is None:
            yield from self._keys(view)
            return
        mask = len(bits) * 8 - 1
        for first in range(0, count, step):
            # All windows starting from first through first+step-1 contain
            # [first+step-1, first+width), including a short final group.
            end = first + self.width
            slot = crc32(view[end - size:end]) & mask
            if bits[slot >> 3] & (1 << (slot & 7)):
                yield from self._keys(view[first:end + step - 1])

    def check(self, tokens, validation):
        view = memoryview(array("I", tokens))
        if len(view) < self.width:
            return
        if validation:
            self.held_out.update(self._keys(view))
            # Very short anchors are less selective and save few lookups.
            if self.width < 8:
                return
            if self._bits is not None:
                self._index(view)
            else:
                self._pending.append(view)
                self._pending_tokens += len(view)
                if self._pending_tokens >= _INDEX_THRESHOLD:
                    self._activate()
        elif any(key in self.held_out for key in self._candidates(view)):
            raise ValueError(f"Validation leakage: shared span of {self.width} tokens")
