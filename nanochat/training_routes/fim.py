"""Prefix-suffix-middle training with ordinary text delimiters, no vocabulary migration."""
from bisect import bisect_right


MARKERS = ("<fim_prefix>", "<fim_suffix>", "<fim_middle>", "<fim_end>")


class FillMiddle:
    def __init__(self, tokenizer, limit, rate):
        self.markers = tuple(tokenizer.encode(text) for text in MARKERS)
        self.room = limit - sum(map(len, self.markers))
        self.bos = tokenizer.get_bos_token_id()
        self.rate = rate
        self.token_bytes = tokenizer.decode_single_token_bytes
        if self.room < 3:
            raise ValueError("FIM needs room for delimiters and three nonempty spans")

    def pretrain(self, document, rng):
        """Reorder complete documents only. NTP trains all spans, including delimiters."""
        if len(document) - 1 > self.room:
            return document
        source = ((document[:-1], document[1:]),)
        reordered = self.transform(source, rng)
        if reordered is source:
            return document
        (ids, targets), = reordered
        return ids + [targets[-1]]

    def transform(self, example, rng):
        (_, tokens), = example
        if len(tokens) < 3 or rng.random() >= self.rate:
            return example
        # Token boundaries can split a UTF-8 character, including at CPT chunk edges.
        boundaries = [i for i, token in enumerate(tokens)
                      if self.token_bytes(token)[0] & 0xC0 != 0x80]
        if boundaries:
            try:
                b"".join(self.token_bytes(t) for t in tokens[boundaries[-1]:]).decode("utf8")
            except UnicodeDecodeError:
                pass
            else:
                boundaries.append(len(tokens))
        starts = [i for i in range(len(boundaries) - 3)
                  if boundaries[i + 3] - boundaries[i] <= self.room]
        if not starts:
            return example
        candidates = [i for i in starts if boundaries[i] <= len(tokens) - self.room]
        index = rng.choice(candidates) if candidates else starts[0]
        start = boundaries[index]
        stop = bisect_right(boundaries, start + self.room) - 1
        left, right = sorted(rng.sample(boundaries[index + 1:stop], 2))
        prefix, suffix, middle, end = self.markers
        prompt = prefix + tokens[start:left] + suffix + tokens[right:boundaries[stop]] + middle
        answer = tokens[left:right] + end
        ids = [self.bos] + prompt + answer[:-1]
        return ((ids, [-100] * len(prompt) + answer),)
