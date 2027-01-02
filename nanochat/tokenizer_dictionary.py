"""Load and measure the tokenizer's optional, one-pass auxiliary corpus."""

import hashlib
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parents[1] / "rust" / "tokenizer_dictionary"
# Put the small categories first so they survive a tight sampling budget.
CATEGORIES = (
    "chinese_punctuation", "english_punctuation", "arabic_digits", "chinese_numbers",
    "common_numbers", "keyboard_symbols", "chinese_chars",
    "chinese_chars_level_2", "chinese_chars_level_3",
)
MAX_CORPUS_SHARE_DENOMINATOR = 100
TWO_CHARACTER_WORDS = "jieba_two_character_words"
EXCLUDED_WORDS = "no_jieba_excluded_words"


def load_dictionary(directory=DIRECTORY, *, include_two_character_words=False):
    categories, files = {}, {}
    excluded = set()
    selected = (*CATEGORIES, EXCLUDED_WORDS, TWO_CHARACTER_WORDS) if include_two_character_words else CATEGORIES
    for category in selected:
        path = directory / f"{category}.txt"
        raw = path.read_bytes()
        decoded = raw.decode("utf-8")
        entries = decoded.splitlines()
        if category in (EXCLUDED_WORDS, TWO_CHARACTER_WORDS):
            han = {char for name, entries in categories.items() if name.startswith("chinese_chars")
                   for char in entries}
            valid = lambda s: len(s) == 2 and all(char in han for char in s)
        elif category == "common_numbers":
            valid = lambda s: len(s) > 1 and s.isascii() and s.isdecimal()
        else:
            valid = lambda s: len(s) == 1 and not s.isspace() and s != "\ufeff"
        if (decoded.startswith("\ufeff") or (not entries and category != EXCLUDED_WORDS)
                or len(set(entries)) != len(entries)
                or not all(map(valid, entries))):
            raise ValueError(f"Invalid auxiliary tokenizer dictionary: {path}")
        files[path.name] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "entries": len(entries),
            "characters": sum(map(len, entries)),
        }
        if category == EXCLUDED_WORDS:
            excluded.update(entries)
            continue
        if category == TWO_CHARACTER_WORDS:
            entries = [entry for entry in entries if entry not in excluded]
        if entries:
            categories[category] = entries
    return categories, files


def dictionary_supplement(entries, sampled_characters, char_budget):
    remaining = min(char_budget, sampled_characters // MAX_CORPUS_SHARE_DENOMINATOR)
    for entry in entries:
        if len(entry) <= remaining:
            yield entry
            remaining -= len(entry)
        if not remaining:
            break


def dictionary_coverage(categories, encode, decode):
    report = {}
    for category, entries in categories.items():
        misses = {}
        total_tokens = 0
        failures = 0
        for entry in entries:
            ids = encode(entry)
            total_tokens += len(ids)
            failures += decode(ids) != entry
            if len(ids) != 1:
                misses[entry] = len(ids)
        report[category] = {
            "entries": len(entries),
            "single_token": len(entries) - len(misses),
            "single_token_rate": 1 - len(misses) / len(entries),
            "total_tokens": total_tokens,
            "roundtrip_errors": failures,
            "non_single_token_entries": misses,
        }
    return report
