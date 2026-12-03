"""Deterministic document-value heuristics for corpus audits.

These scores are diagnostics for data review and controlled A/B planning.  They
are not a learned quality model and must not be reported as measured capability
or training improvement.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_MARKDOWN_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+\S")
_MARKDOWN_LIST_RE = re.compile(r"(?m)^\s{0,3}(?:[-*+]|\d+[.)])\s+\S")
_MARKDOWN_TABLE_RE = re.compile(r"(?m)^\s*\|.+\|\s*$")
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s{0,3}>\s+\S")
_FENCED_CODE_RE = re.compile(r"(?m)^\s*```")
_CODE_LINE_RE = re.compile(
    r"(?m)^\s*(?:def |class |import |from .* import |function |const |let |var |"
    r"public |private |protected |fn |#include|package |using )"
)
_MINIFIED_LINE_RE = re.compile(r"[^\n\s]{240,}")
_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u30ff]")


@dataclass(frozen=True)
class DocumentValueSignals:
    structure_score: float
    language_mix: dict[str, float]
    information_density: float
    char_entropy: float
    repeated_line_ratio: float
    code_like: bool
    minified_code_like: bool
    low_value_flags: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "structure_score": self.structure_score,
            "language_mix": self.language_mix,
            "information_density": self.information_density,
            "char_entropy": self.char_entropy,
            "repeated_line_ratio": self.repeated_line_ratio,
            "code_like": self.code_like,
            "minified_code_like": self.minified_code_like,
            "low_value_flags": list(self.low_value_flags),
        }


def _ratio(count: int, total: int) -> float:
    return count / total if total else 0.0


def language_mix(text: str) -> dict[str, float]:
    chars = [char for char in text if not char.isspace()]
    total = len(chars)
    return {
        "han": _ratio(len(_HAN_RE.findall(text)), total),
        "latin": _ratio(len(_LATIN_RE.findall(text)), total),
        "cyrillic": _ratio(len(_CYRILLIC_RE.findall(text)), total),
        "kana": _ratio(len(_HIRAGANA_KATAKANA_RE.findall(text)), total),
        "other": _ratio(
            sum(
                1
                for char in chars
                if not (
                    _HAN_RE.fullmatch(char)
                    or _LATIN_RE.fullmatch(char)
                    or _CYRILLIC_RE.fullmatch(char)
                    or _HIRAGANA_KATAKANA_RE.fullmatch(char)
                    or char.isdigit()
                    or char.isascii()
                )
            ),
            total,
        ),
    }


def structure_score(text: str) -> float:
    markers = 0
    markers += min(3, len(_MARKDOWN_HEADING_RE.findall(text))) * 2
    markers += min(6, len(_MARKDOWN_LIST_RE.findall(text)))
    markers += min(3, len(_MARKDOWN_TABLE_RE.findall(text)))
    markers += min(3, len(_BLOCKQUOTE_RE.findall(text)))
    markers += min(2, len(_FENCED_CODE_RE.findall(text)))
    if "\n\n" in text:
        markers += 1
    return min(1.0, markers / 8.0)


def information_density(text: str) -> float:
    tokens = [token.casefold() for token in _TOKEN_RE.findall(text)]
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def char_entropy(text: str) -> float:
    chars = [char for char in text if not char.isspace()]
    if not chars:
        return 0.0
    total = len(chars)
    counts = Counter(chars)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def repeated_line_ratio(text: str) -> float:
    lines = [" ".join(line.split()).casefold() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 4:
        return 0.0
    counts = Counter(lines)
    repeated = sum(count for count in counts.values() if count > 1)
    return repeated / len(lines)


def code_like(text: str) -> bool:
    return bool(_FENCED_CODE_RE.search(text) or _CODE_LINE_RE.search(text))


def minified_code_like(text: str) -> bool:
    if _MINIFIED_LINE_RE.search(text):
        return True
    for line in text.splitlines() or [text]:
        compact = "".join(line.split())
        if len(compact) >= 200 and sum(compact.count(char) for char in "{};") >= 12:
            return True
    return False


def document_value_signals(text: str) -> DocumentValueSignals:
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    density = information_density(text)
    entropy = char_entropy(text)
    repeated = repeated_line_ratio(text)
    mixed = language_mix(text)
    is_code = code_like(text)
    is_minified = minified_code_like(text)
    flags = []
    if len(text.strip()) < 80:
        flags.append("too_short_for_pretrain_signal")
    if density < 0.20 and len(_TOKEN_RE.findall(text)) >= 20:
        flags.append("low_unique_token_ratio")
    if entropy < 2.5 and len(text.strip()) >= 80:
        flags.append("low_character_entropy")
    if repeated >= 0.50:
        flags.append("repeated_line_template")
        if "low_unique_token_ratio" not in flags:
            flags.append("low_unique_token_ratio")
    if mixed["cyrillic"] >= 0.20 and mixed["han"] >= 0.20:
        flags.append("mixed_han_cyrillic_review")
    if is_minified:
        flags.append("minified_code_like")
    return DocumentValueSignals(
        structure_score=structure_score(text),
        language_mix=mixed,
        information_density=density,
        char_entropy=entropy,
        repeated_line_ratio=repeated,
        code_like=is_code,
        minified_code_like=is_minified,
        low_value_flags=tuple(flags),
    )
