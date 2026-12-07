from collections import Counter
from itertools import pairwise


def recount_merges(pretoken_bytes, steps):
    """Recount weighted adjacent pairs from scratch before each merge."""
    counts = Counter(pretoken_bytes)
    words = [(tuple(word), frequency) for word, frequency in counts.items()]
    tokens = [bytes([byte]) for byte in range(256)]
    for rank in range(256, 256 + steps):
        pairs = Counter()
        for word, frequency in words:
            for pair in pairwise(word):
                pairs[pair] += frequency
        if not pairs:
            break
        left, right = min(pairs, key=lambda pair: (-pairs[pair], pair))
        tokens.append(tokens[left] + tokens[right])
        for index, (word, frequency) in enumerate(words):
            merged = []
            cursor = 0
            while cursor < len(word):
                if word[cursor : cursor + 2] == (left, right):
                    merged.append(rank)
                    cursor += 2
                else:
                    merged.append(word[cursor])
                    cursor += 1
            words[index] = (tuple(merged), frequency)
        yield tokens[rank], rank
