"""Code infilling with ordinary text delimiters and two prompt orders."""
from bisect import bisect_right


MARKERS = ("<fim_prefix>", "<fim_suffix>", "<fim_middle>", "<fim_end>")


def transform_for_source(fim, source, allowed, example, rng):
    """Apply CPT infilling only to explicitly designated code sources."""
    return fim.transform(example, rng) if source in allowed else example


def fim_options(parser):
    parser.add_argument("--fim-rate", type=float, default=0., help="Reorder eligible samples for code infilling")
    parser.add_argument("--fim-spm-rate", type=float, default=0.,
                        help="Probability of suffix-first order conditional on an infilling sample")


def check_fim_rates(rate, spm_rate):
    for name, value in (("fim-rate", rate), ("fim-spm-rate", spm_rate)):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"--{name} must be in [0, 1]")
    if spm_rate and not rate:
        raise ValueError("--fim-spm-rate requires a positive --fim-rate")


class FillMiddle:
    def __init__(self, tokenizer, limit, rate, spm_rate=0.):
        check_fim_rates(rate, spm_rate)
        self.markers = tuple(tokenizer.encode(text) for text in MARKERS)
        self.room = limit - sum(map(len, self.markers))
        self.bos = tokenizer.get_bos_token_id()
        self.rate = rate
        self.spm_rate = spm_rate
        self.token_bytes = tokenizer.decode_single_token_bytes
        # At most one flag per encountered vocabulary ID, scoped to this
        # tokenizer. Never retain documents, token byte strings or RNG state.
        self._leading = {}
        if self.room < 3:
            raise ValueError("FIM needs room for delimiters and three nonempty spans")

    def completion_prompt(self, prefix, suffix, *, spm=False):
        """Return BOS and the full prompt. Encode prefix and suffix separately before calling."""
        if type(spm) is not bool or len(prefix) + len(suffix) >= self.room:
            raise ValueError("Expected a boolean prompt order and room for a middle token and end marker")
        p, s, m, _ = self.markers
        if spm:
            # SPM variant 2 keeps the prefix contiguous with the generated middle.
            return [self.bos, *p, *s, *suffix, *m, *prefix]
        return [self.bos, *p, *prefix, *s, *suffix, *m]

    def pretrain(self, document, rng):
        """Reorder complete documents only. NTP trains all spans, including delimiters."""
        if len(document) - 1 > self.room:
            return document
        parts = self._parts(document, rng, skip_bos=True)
        if parts is None:
            return document
        prompt, answer = parts
        return prompt + answer

    def _window(self, tokens, rng=None):
        # Token boundaries can split a UTF-8 character, including at CPT chunk edges.
        boundaries = []
        leading = self._leading
        for i, token in enumerate(tokens):
            start = leading.get(token)
            if start is None:
                start = leading[token] = self.token_bytes(token)[0] & 0xC0 != 0x80
            if start:
                boundaries.append(i)
        if boundaries:
            try:
                b"".join(self.token_bytes(t) for t in tokens[boundaries[-1]:]).decode("utf8")
            except UnicodeDecodeError:
                pass
            else:
                boundaries.append(len(tokens))
        # Prefer starts that can fill the window. If none can, the original
        # sampler uses the first valid start without consuming a choice draw.
        latest = len(tokens) - self.room
        candidates = []
        for i in range(len(boundaries) - 3):
            if boundaries[i + 3] - boundaries[i] > self.room:
                continue
            if rng is None or boundaries[i] > latest:
                if not candidates:
                    return boundaries, i
                break
            candidates.append(i)
        return boundaries, rng.choice(candidates) if candidates else None

    def eligible(self, example):
        """Use the same window constraints as transform, without advancing the sampler."""
        (_, tokens), = example
        return len(tokens) >= 3 and self._window(tokens)[1] is not None

    def _parts(self, tokens, rng, *, skip_bos=False):
        # BASE can reject the draw before copying either shifted sequence.
        if len(tokens) < (4 if skip_bos else 3) or rng.random() >= self.rate:
            return None
        if skip_bos:
            tokens = tokens[1:]
        boundaries, index = self._window(tokens, rng)
        if index is None:
            return None
        start = boundaries[index]
        stop = bisect_right(boundaries, start + self.room) - 1
        # Sampling indices has the same population order and RNG draws as
        # sampling a slice of the boundaries, without copying that slice.
        a, b = sorted(rng.sample(range(index + 1, stop), 2))
        left, right = boundaries[a], boundaries[b]
        # Keep the legacy PSM sampler's RNG state when SPM is disabled.
        spm = self.spm_rate > 0 and rng.random() < self.spm_rate
        prompt = self.completion_prompt(tokens[start:left], tokens[right:boundaries[stop]], spm=spm)
        answer = tokens[left:right] + self.markers[-1]
        return prompt, answer

    def transform(self, example, rng):
        (_, tokens), = example
        parts = self._parts(tokens, rng)
        if parts is None:
            return example
        prompt, answer = parts
        ids = prompt + answer[:-1]
        return ((ids, [-100] * (len(prompt) - 1) + answer),)
