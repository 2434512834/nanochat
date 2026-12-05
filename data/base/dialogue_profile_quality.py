"""Read-only message quality measurements and optional language identification."""

from collections import Counter
from math import sqrt
import re

from nanochat.data_quality.data_safety import scan_text_safety
from nanochat.data_quality.text_cleaning import normalize_nfc_whitespace_key

STRUCTURE_HISTOGRAMS = ("lines_per_message", "paragraphs_per_message", "sentences_per_message",
                        "line_characters", "paragraph_characters", "sentence_characters")
SENTENCE_END = re.compile(r"[。！？!?…]+|\.+(?=\s|$)")
LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)、])\s+")


def repeat_ratio_bucket(duplicates, total):
    return str(10 * (10 * duplicates // total)) if total else "undefined"


def ngram_counts(values, prefix, orders):
    result = {}
    for order in orders:
        positions = max(len(values) - order + 1, 0)
        distinct = len({values[i:i + order] for i in range(positions)})
        result[f"{prefix}_{order}"] = positions, positions - distinct
    return result


def text_structure(text, paragraphs):
    measurements = Counter()
    lines = text.splitlines()
    sentences = []
    starts_at = 0
    terminated = 0
    for ending in SENTENCE_END.finditer(text):
        fragment = text[starts_at:ending.end()].strip()
        if fragment:
            sentences.append(fragment)
            terminated += 1
        starts_at = ending.end()
    if tail := text[starts_at:].strip():
        sentences.append(tail)
    for name, items in (("line", lines), ("paragraph", paragraphs), ("sentence", sentences)):
        measurements[name + "s_per_message", len(items)] += 1
        for item in items:
            measurements[name + "_characters", len(item)] += 1
    counts = {
        "lines": len(lines), "blank_lines": sum(not line.strip() for line in lines),
        "list_lines": sum(bool(LIST_ITEM.match(line)) for line in lines),
        "sentences": len(sentences), "sentences_with_terminal_punctuation": terminated,
        "short_sentences": sum(len(sentence) <= 5 for sentence in sentences),
        "long_sentences": sum(len(sentence) > 120 for sentence in sentences),
    }
    measurements.update({("text_structure_counts", key): value for key, value in counts.items()})
    keys = [normalize_nfc_whitespace_key(sentence) for sentence in sentences]
    return measurements, {
        "repeated_sentences": repeat_ratio_bucket(len(keys) - len(set(keys)), len(keys)),
        "repeated_paragraph_characters": repeat_ratio_bucket(
            sum(map(len, paragraphs)) - sum(map(len, set(paragraphs))), len(text)),
    }


def safety_labels(text):
    return sorted({(item.category, item.severity, item.label) for item in scan_text_safety(text)})


def binned_rank_correlation(groups):
    pairs = [(tuple(map(int, pair.split(","))), count) for pair, count in groups.items()]
    total = sum(count for _, count in pairs)
    if total < 2:
        return {"pairs": total, "rho": None}
    ranks = []
    for axis in (0, 1):
        marginal = Counter()
        for pair, count in pairs:
            marginal[pair[axis]] += count
        rank_map, before = {}, 0
        for label, count in sorted(marginal.items()):
            rank_map[label] = before + (count + 1) / 2 - (total + 1) / 2
            before += count
        ranks.append(rank_map)
    xx = yy = xy = 0
    for (first, second), count in pairs:
        x, y = ranks[0][first], ranks[1][second]
        xx += count * x * x
        yy += count * y * y
        xy += count * x * y
    return {"pairs": total, "rho": xy / sqrt(xx * yy) if xx and yy else None}


def language_detector(minimum_confidence=0.8, minimum_letters=8):
    try:
        from langdetect import DetectorFactory
        from langdetect.detector_factory import PROFILES_DIRECTORY
        from langdetect.lang_detect_exception import LangDetectException
    except ImportError as exc:
        raise ValueError("--language-id requires the optional langdetect package (nanochat[eval])") from exc
    factory = DetectorFactory()
    factory.load_profile(PROFILES_DIRECTORY)
    factory.set_seed(0)

    def detect(text):
        if sum(char.isalpha() for char in text) < minimum_letters:
            return "unknown", None
        try:
            detector = factory.create()
            detector.append(text)
            top = detector.get_probabilities()[0]
        except (LangDetectException, IndexError):
            return "unknown", None
        return (top.lang if top.prob >= minimum_confidence else "unknown"), top.prob

    return detect
