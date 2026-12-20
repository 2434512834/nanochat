"""Stream local training text against a character-shingle index of held-out prompts."""

from collections import Counter, defaultdict
import hashlib
import json
import unicodedata


def _normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected training text to be a string")
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def _shingles(text, width):
    return {text[i:i + width] for i in range(len(text) - width + 1)}


def _training_texts(row):
    prompt = row.get("prompt", row.get("messages", row.get("text")))
    if isinstance(prompt, str):
        yield prompt
    elif isinstance(prompt, list):
        for message in prompt:
            if message.get("role") == "user":
                yield message["content"]
    else:
        raise ValueError("Expected a prompt, messages or text field")


def scan_near_overlap(cases, paths, *, threshold=.8, width=4):
    if not 0 < threshold <= 1 or type(width) is not int or not 2 <= width <= 12:
        raise ValueError("Near overlap needs threshold in (0, 1] and shingle width in [2, 12]")
    index, exact, sizes, names = defaultdict(list), defaultdict(list), [], []
    for case in cases:
        for message in case["messages"]:
            if message["role"] != "user":
                continue
            text = _normalize(message["content"])
            if not text:
                continue
            grams = _shingles(text, width)
            exact[text].append(len(sizes))
            for gram in grams:
                index[gram].append(len(sizes))
            sizes.append(len(grams))
            names.append(case["id"])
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
                    row = json.loads(raw)
                    if not isinstance(row, dict):
                        raise ValueError("Expected a JSON object")
                    texts = list(_training_texts(row))
                    if not texts:
                        raise ValueError("No auditable training text")
                    normalized = [_normalize(text) for text in texts]
                except (ValueError, KeyError, AttributeError, TypeError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
                rows += 1
                for text in normalized:
                    grams = _shingles(text, width)
                    counts = Counter(item for gram in grams for item in index.get(gram, ()))
                    scores = {
                        item: score
                        for item, shared in counts.items()
                        if (score := shared / (sizes[item] + len(grams) - shared)) >= threshold
                    }
                    scores.update((item, 1.) for item in exact.get(text, ()))
                    for item, score in scores.items():
                        name = names[item]
                        if score > matches.get(name, {}).get("score", 0):
                            matches[name] = dict(source=str(path), line=number, score=score)
        if rows < 1:
            raise ValueError(f"No auditable rows in {path}")
        sources.append(dict(path=str(path), sha256=digest.hexdigest(), rows=rows))
    return dict(method="nfkc-casefold-alnum-char-jaccard-v1", width=width, threshold=threshold,
                prompts=len(sizes), sources=sources, matches=dict(sorted(matches.items())))
