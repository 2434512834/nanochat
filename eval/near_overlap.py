"""Stream local training text against a character-shingle index of held-out prompts."""

from collections import Counter, defaultdict
import hashlib
import re
import unicodedata

from eval.training_text import training_texts
from nanochat.training_routes.admission import parse_training_row


# Keep arithmetic next to numbers without treating ordinary sentence punctuation
# as significant. A decimal point must have digits on both sides.
_NUMERIC_TEXT = re.compile(r"[^\W_]+|(?<=\d)\.(?=\d)|(?<=\d)[+*/=<>^%~-]|[+*/=<>^%~-](?=\d)")
_OPERATORS = str.maketrans({"\u2212": "-", "\u00d7": "*", "\u00f7": "/"})


def _normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected training text to be a string")
    text.encode("utf-8")  # Reject isolated surrogates before filtering punctuation.
    folded = unicodedata.normalize("NFKC", text).casefold()
    compact = "".join(folded.split()).translate(_OPERATORS)
    return "".join(_NUMERIC_TEXT.findall(compact))


def _shingles(text, width):
    return {text[i:i + width] for i in range(len(text) - width + 1)}


_SHINGLE_BLOCK = 4096


def _scan_shingles(text, width, index, largest, threshold, check_containment):
    """Return (distinct shingles, containment only). Never use a partial set for Jaccard."""
    windows = len(text) - width + 1
    if windows <= _SHINGLE_BLOCK or largest / windows >= threshold:
        return _shingles(text, width), False
    grams = set()
    containment_only = False
    for start in range(0, windows, _SHINGLE_BLOCK):
        # Partition starting offsets. The shared suffix keeps cross-block shingles.
        block = _shingles(text[start:start + _SHINGLE_BLOCK + width - 1], width)
        if containment_only:
            grams.update(gram for gram in block if gram in index)
            continue
        grams.update(block)
        # Intersection <= largest held-out set, union >= distinct grams seen.
        # Compare the ratios directly so a tie at the threshold stays eligible.
        if largest / len(grams) < threshold:
            if not check_containment:
                return set(), True
            grams = {gram for gram in grams if gram in index}
            containment_only = True
    return grams, containment_only


def _scores(text, index, sizes, width, min_contained_chars, *, grams=None, threshold=0., largest=None):
    containment_only = False
    if grams is None:
        if largest is None:
            largest = max(sizes.values(), default=0) if threshold else 0
        grams, containment_only = _scan_shingles(
            text, width, index, largest, threshold, min_contained_chars is not None,
        )
    if not grams:
        if not containment_only and text in sizes:
            yield text, 1.
        return
    counts = Counter(prompt for gram in grams for prompt in index.get(gram, ()))
    for prompt, shared in counts.items():
        # All shingles can occur out of order. Verify contiguity before awarding full credit.
        if (min_contained_chars is not None and len(prompt) >= min_contained_chars
                and shared == sizes[prompt] and prompt in text):
            yield prompt, 1.
        elif not containment_only:
            score = shared / (sizes[prompt] + len(grams) - shared)
            if score >= threshold:
                yield prompt, score


def scan_near_overlap(cases, paths, *, threshold=.8, width=4, min_contained_chars=None):
    if (type(threshold) not in (int, float) or not 0 < threshold <= 1
            or type(width) is not int or not 2 <= width <= 12):
        raise ValueError("Near overlap needs threshold in (0, 1] and shingle width in [2, 12]")
    if min_contained_chars is not None and (type(min_contained_chars) is not int or min_contained_chars < width):
        raise ValueError("Minimum contained prompt length must be at least the shingle width")
    # Multi-turn suites repeat earlier prompts. Index each normalized prompt once.
    names = defaultdict(list)
    for case in cases:
        for message in case["messages"]:
            if message["role"] != "user":
                continue
            text = _normalize(message["content"])
            if not text:
                continue
            names[text].append(case["id"])
    index, sizes = defaultdict(list), {}
    for prompt in names:
        grams = _shingles(prompt, width)
        sizes[prompt] = len(grams)
        for gram in grams:
            index[gram].append(prompt)
    largest = max(sizes.values(), default=0)
    matches = {}
    sources = []
    for path in paths:
        digest = hashlib.sha256()
        rows = 0
        with path.open("rb") as stream:
            for number, raw in enumerate(stream, 1):
                digest.update(raw)
                if not raw.strip():
                    continue
                try:
                    row = parse_training_row(raw.decode("utf-8"))
                    normalized = {_normalize(text) for text in training_texts(row)}
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
                rows += 1
                for text in normalized:
                    for prompt, score in _scores(text, index, sizes, width, min_contained_chars,
                                                 threshold=threshold, largest=largest):
                        for name in names[prompt]:
                            if score > matches.get(name, {}).get("score", 0):
                                matches[name] = dict(source=str(path), line=number, score=score)
        if rows < 1:
            raise ValueError(f"No auditable rows in {path}")
        sources.append(dict(path=str(path), sha256=digest.hexdigest(), rows=rows))
    return dict(method="nfkc-casefold-numeric-char-jaccard-v3", width=width, threshold=threshold,
                min_contained_chars=min_contained_chars, prompts=sum(map(len, names.values())),
                unique_prompts=len(names), sources=sources, matches=dict(sorted(matches.items())))
