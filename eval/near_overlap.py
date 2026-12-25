"""Stream local training text against a character-shingle index of held-out prompts."""

from collections import Counter, defaultdict
import hashlib
import unicodedata

from eval.training_text import training_texts
from nanochat.training_routes.admission import parse_training_row


def _normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected training text to be a string")
    text.encode("utf-8")  # Reject isolated surrogates before filtering punctuation.
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def _shingles(text, width):
    return {text[i:i + width] for i in range(len(text) - width + 1)}


def _scores(text, index, sizes, width, min_contained_chars):
    grams = _shingles(text, width)
    if not grams:
        if text in sizes:
            yield text, 1.
        return
    counts = Counter(prompt for gram in grams for prompt in index.get(gram, ()))
    for prompt, shared in counts.items():
        # All shingles can occur out of order. Verify contiguity before awarding full credit.
        if (min_contained_chars is not None and len(prompt) >= min_contained_chars
                and shared == sizes[prompt] and prompt in text):
            yield prompt, 1.
        else:
            yield prompt, shared / (sizes[prompt] + len(grams) - shared)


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
                    for prompt, score in _scores(text, index, sizes, width, min_contained_chars):
                        if score < threshold:
                            continue
                        for name in names[prompt]:
                            if score > matches.get(name, {}).get("score", 0):
                                matches[name] = dict(source=str(path), line=number, score=score)
        if rows < 1:
            raise ValueError(f"No auditable rows in {path}")
        sources.append(dict(path=str(path), sha256=digest.hexdigest(), rows=rows))
    return dict(method="nfkc-casefold-alnum-char-jaccard-v2", width=width, threshold=threshold,
                min_contained_chars=min_contained_chars, prompts=sum(map(len, names.values())),
                unique_prompts=len(names), sources=sources, matches=dict(sorted(matches.items())))
