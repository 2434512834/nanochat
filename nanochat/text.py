"""Shared text-cleaning contracts for training and data preparation.

The normalizers are intentionally narrower than Unicode NFKC.  They unify
line endings and full-width ASCII where appropriate without rewriting
unrelated symbols such as circled numbers, superscripts, or ligatures.
"""

import re
import unicodedata


def normalize_tokenizer_text(text):
    """Apply the tokenizer's fixed NFC text-normalization contract."""
    if not isinstance(text, str):
        raise ValueError(f"Tokenizer text must be str, got {type(text).__name__}")
    return unicodedata.normalize("NFC", text)


def tokenizer_document_window(text, doc_cap, *, rng=None):
    """Cap NFC text, optionally sampling its start with the caller's seeded RNG."""
    if isinstance(doc_cap, bool) or not isinstance(doc_cap, int) or doc_cap < 1:
        raise ValueError("doc_cap must be a positive integer")
    text = normalize_tokenizer_text(text)
    start = rng.randrange(len(text) - doc_cap + 1) if rng is not None and len(text) > doc_cap else 0
    return text[start : start + doc_cap]


TEXT_PROFILE_PROSE = "prose"
TEXT_PROFILE_CODE_MATH = "code_math"
TEXT_PROFILE_LAYOUT = "layout"
DEFAULT_SFT_TEXT_PROFILE = TEXT_PROFILE_LAYOUT
TEXT_PROFILES = (TEXT_PROFILE_PROSE, TEXT_PROFILE_CODE_MATH, TEXT_PROFILE_LAYOUT)

# Protocol spellings are escaped while raw corpus text is cleaned.  They are
# registered separately as atomic tokenizer tokens and must not survive in
# ordinary pretraining documents.
TOKENIZER_RESERVED_STRINGS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<think>",
    "</think>",
)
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


def validate_text_characters(text, *, source):
    if "\ufeff" in text:
        raise ValueError(f"{source} contains an embedded Unicode BOM")
    if "\ufffd" in text:
        raise ValueError(f"{source} contains Unicode replacement characters")
    invalid = {
        char for char in text
        if unicodedata.category(char) in {"Cc", "Cs"} and char not in "\t\n"
    }
    if invalid:
        codes = ", ".join(f"U+{ord(char):04X}" for char in sorted(invalid))
        raise ValueError(f"{source} contains unsupported control characters or surrogates: {codes}")


def normalize_pretrain_text(text):
    """Normalize raw pretraining text without collapsing meaningful layout.

    This matches the tokenizer's NFC contract, normalizes line endings,
    preserves document layout, and rejects replacement/control characters that
    would make a supposedly clean corpus ambiguous.
    """
    text = _normalize_common_text(text)
    validate_text_characters(text, source="pretraining document")
    text = unicodedata.normalize("NFC", text)
    text = escape_tokenizer_reserved_strings(text)
    if not text.strip():
        raise ValueError("pretraining document is empty after cleaning")
    return text
