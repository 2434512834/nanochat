"""Shared text-cleaning contracts for corpus preparation and auditing.

The normalizers are intentionally narrower than Unicode NFKC.  They unify
line endings and full-width ASCII where appropriate without rewriting
unrelated symbols such as circled numbers, superscripts, or ligatures.
"""

import re
import unicodedata

from nanochat.data_quality.unicode_controls import (
    UnicodeFormatControlError,
    invalid_control_codepoints,
    iter_format_controls,
)
from nanochat.tokenizer.text import TOKENIZER_RESERVED_STRINGS


TEXT_PROFILE_PROSE = "prose"
TEXT_PROFILE_CODE_MATH = "code_math"
TEXT_PROFILE_LAYOUT = "layout"
DEFAULT_SFT_TEXT_PROFILE = TEXT_PROFILE_LAYOUT
TEXT_PROFILES = (TEXT_PROFILE_PROSE, TEXT_PROFILE_CODE_MATH, TEXT_PROFILE_LAYOUT)

# Protocol spellings are escaped while raw corpus text is cleaned.  They are
# registered separately as atomic tokenizer tokens and must not survive in
# ordinary pretraining documents.
_TOKENIZER_RESERVED_RE = re.compile(
    "|".join(
        re.escape(token) for token in sorted(TOKENIZER_RESERVED_STRINGS, key=len, reverse=True)
    )
)
TOKENIZER_RESERVED_ESCAPE_TABLE = str.maketrans({"<": "[", ">": "]"})

_FULLWIDTH_ASCII_OFFSET = 0xFEE0
FULLWIDTH_ALNUM_CHAR_MAP = {
    **{
        chr(code): chr(code - _FULLWIDTH_ASCII_OFFSET)
        for start, stop in ((0xFF10, 0xFF1A), (0xFF21, 0xFF3B), (0xFF41, 0xFF5B))
        for code in range(start, stop)
    },
    "\u3000": " ",
}
FULLWIDTH_ASCII_CHAR_MAP = {
    **{chr(code): chr(code - _FULLWIDTH_ASCII_OFFSET) for code in range(0xFF01, 0xFF5F)},
    "\u3000": " ",
}
PROSE_TRANSLATION_TABLE = str.maketrans(FULLWIDTH_ALNUM_CHAR_MAP)
CODE_MATH_TRANSLATION_TABLE = str.maketrans(FULLWIDTH_ASCII_CHAR_MAP)
_MATH_SPACING_RE = re.compile(r"\s*([+\-*/=^<>≤≥≠±])\s*")
_LAYOUT_SENSITIVE_KEY_RE = re.compile(r'''[\n`"'“”‘’｢｣＂＇\\;{}()\[\]]''')
_SIMPLE_MATH_RE = re.compile(
    r"(?:[A-Za-z]|[0-9]+(?:\.[0-9]+)?)(?:[+\-*/=^<>≤≥≠±](?:[A-Za-z]|[0-9]+(?:\.[0-9]+)?))+"
)


def validate_text_profile(profile):
    if profile not in TEXT_PROFILES:
        raise ValueError(f"text_profile must be one of {TEXT_PROFILES}, got {profile!r}")
    return profile


def _normalize_common_text(text):
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    # U+FEFF is a BOM only at the start of a decoded record.  Removing every
    # occurrence would silently rewrite legitimate document content.
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _trim_outer_blank_lines(lines):
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def normalize_prose_text(text):
    """Normalize ordinary prose while retaining natural-language punctuation."""
    text = _normalize_common_text(text).translate(PROSE_TRANSLATION_TABLE)
    lines = [" ".join(line.strip().split()) for line in text.split("\n")]
    return _trim_outer_blank_lines(lines)


def normalize_code_math_text(text):
    """Normalize code/math width and line endings without destroying layout."""
    text = _normalize_common_text(text).translate(CODE_MATH_TRANSLATION_TABLE)
    lines = [line.rstrip() for line in text.split("\n")]
    return _trim_outer_blank_lines(lines)


def normalize_text_content(text, *, preserve_layout=False, profile=None):
    """Dispatch to the prose or code/math normalization contract."""
    if profile is None:
        profile = TEXT_PROFILE_CODE_MATH if preserve_layout else TEXT_PROFILE_PROSE
    else:
        validate_text_profile(profile)
        if preserve_layout and profile == TEXT_PROFILE_PROSE:
            raise ValueError("preserve_layout=True conflicts with text_profile='prose'")
    if profile == TEXT_PROFILE_LAYOUT:
        return _normalize_common_text(text)
    if profile == TEXT_PROFILE_CODE_MATH:
        return normalize_code_math_text(text)
    return normalize_prose_text(text)


def normalize_nfc_casefold_key(text):
    """Return the shared semantic key used by corpus duplicate audits.

    This intentionally does not apply NFKC, width conversion, or math-specific
    rewriting.  Those transformations belong to explicitly selected profiles,
    not the generic corpus identity contract.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def normalize_nfc_whitespace_key(text):
    """Return a case-preserving NFC key for code/math-sensitive identity checks."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return " ".join(unicodedata.normalize("NFC", text).split())


def semantic_text_key(text):
    """Preserve structured prompts; fold whitespace and math spacing in simple text."""
    text = _normalize_common_text(text)
    width_normalized = text.translate(CODE_MATH_TRANSLATION_TABLE)
    if _LAYOUT_SENSITIVE_KEY_RE.search(width_normalized) or width_normalized.startswith((" ", "\t")):
        return unicodedata.normalize("NFC", text)
    normalized = normalize_nfc_whitespace_key(width_normalized)
    compact_math = _MATH_SPACING_RE.sub(r"\1", normalized)
    if compact_math != normalized and _SIMPLE_MATH_RE.fullmatch(compact_math):
        return compact_math
    return normalized


def escape_tokenizer_reserved_strings(text):
    """Escape tokenizer protocol spellings without dropping their readable names."""
    return _TOKENIZER_RESERVED_RE.sub(
        lambda match: match.group(0).translate(TOKENIZER_RESERVED_ESCAPE_TABLE),
        text,
    )


class InvalidTextControlError(ValueError):
    """Text contains a disallowed control character or surrogate."""


class EmptyPretrainTextError(ValueError):
    """A pretraining document has no text after normalization."""


def validate_text_characters(text, *, source, base_policy=False):
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if base_policy:
        findings = tuple(iter_format_controls(text, allow_initial_bom=True))
        if any(not item.allowed for item in findings):
            raise UnicodeFormatControlError(source, findings)
        text = text.removeprefix("\ufeff")
    if "\ufeff" in text:
        raise ValueError(f"{source} contains an embedded Unicode BOM")
    if "\ufffd" in text:
        raise ValueError(f"{source} contains Unicode replacement characters")
    invalid = invalid_control_codepoints(text, allow_cr=base_policy)
    invalid.update(char for char in "\u202d\u202e" if char in text)
    if invalid:
        codes = ", ".join(f"U+{ord(char):04X}" for char in sorted(invalid))
        raise InvalidTextControlError(f"{source} contains unsupported control characters or surrogates: {codes}")


def normalize_pretrain_text(text):
    """Normalize raw pretraining text without collapsing meaningful layout.

    This applies NFC and normalizes line endings,
    preserves document layout, and rejects replacement/control characters that
    would make a supposedly clean corpus ambiguous.
    """
    validate_text_characters(text, source="pretraining document", base_policy=True)
    text = _normalize_common_text(text)
    text = unicodedata.normalize("NFC", text)
    text = escape_tokenizer_reserved_strings(text)
    if not text.strip():
        raise EmptyPretrainTextError("pretraining document is empty after cleaning")
    return text
