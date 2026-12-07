"""Shared, layout-aware text checks and evidence without sensitive matches."""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from opencc import OpenCC
import regex

from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.data_quality.text_cleaning import (
    EmptyPretrainTextError, escape_tokenizer_reserved_strings, normalize_pretrain_text,
    normalize_text_content, validate_text_characters, validate_text_profile,
)
from nanochat.data_quality.text_policy import BASE_DIALOGUE_POLICY

TEXT_VALIDATION_VERSION = "nanochat.text_validation.v1"
TEXT_RULE_VERSIONS = {"normalization": "nanochat.text_normalization.v1",
                      "safety": "nanochat.text_safety.v1", "language": "nanochat.text_language.v1"}
LANGUAGE_RULES = ("traditional_or_mixed_chinese", "japanese_kana", "hangul_without_han")
SAFETY_RULES = ("high_risk_text", "personal_information")
CODE_SPANS = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`")
MATH_SPANS = re.compile(r"\$\$[\s\S]*?\$\$|(?<!\$)\$[^$\n]+\$(?!\$)|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]")
HAN = regex.compile(r"\p{Script=Han}")
KANA = regex.compile(r"[\p{Script=Hiragana}\p{Script=Katakana}]")
HANGUL = regex.compile(r"\p{Script=Hangul}")


def language_prose(text):
    return MATH_SPANS.sub(" ", CODE_SPANS.sub(" ", text))


def han_style_evidence(prose, simplified, traditional=None, *, eligible):
    if not eligible:
        return set()
    evidence = set()
    if simplified.convert(prose) != prose:
        evidence.add("traditional")
    if traditional is not None and traditional.convert(prose) != prose:
        evidence.add("simplified")
    return evidence


@lru_cache(maxsize=1)
def default_simplifier():
    return OpenCC("t2s.json")


def language_rejections(text, simplified=None):
    prose = language_prose(text)
    han, kana, hangul = HAN.search(prose), KANA.search(prose), HANGUL.search(prose)
    if han_style_evidence(prose, simplified or default_simplifier(), eligible=bool(han and not kana and not hangul)):
        yield "traditional_or_mixed_chinese"
    if kana:
        yield "japanese_kana"
    if hangul and not han:
        yield "hangul_without_han"


def safety_labels(text):
    return sorted({(finding.category, finding.severity, finding.label) for finding in scan_text_safety(text)})


def text_validation_identity(policy):
    return {"version": TEXT_VALIDATION_VERSION, "rules": dict(TEXT_RULE_VERSIONS), "policy": policy.identity()}


@dataclass(frozen=True)
class TextValidationResult:
    normalized_text: str | None
    rejection_reasons: tuple[str, ...]
    findings: tuple[tuple[str, str, str], ...]
    language_findings: tuple[str, ...]

    @property
    def accepted(self):
        return not self.rejection_reasons


def validate_and_normalize_text(text, *, policy=BASE_DIALOGUE_POLICY, profile="layout",
                                simplified=None, ignored_rules=(), collect_language=False):
    validate_text_profile(profile)
    try:
        if profile == "layout":
            normalized = normalize_pretrain_text(text)
        else:
            validate_text_characters(text, source="text", allow_initial_bom=True)
            normalized = escape_tokenizer_reserved_strings(unicodedata.normalize("NFC", normalize_text_content(text, profile=profile)))
            if not normalized.strip():
                raise EmptyPretrainTextError("empty normalized text")
    except (TypeError, ValueError):
        return TextValidationResult(None, ("invalid_text",), tuple(safety_labels(text)) if isinstance(text, str) else (), ())
    safety = tuple(safety_labels(normalized))
    reasons = []
    if policy.block_safety:
        if any(severity in BLOCKING_SEVERITIES and category not in BLOCKING_CATEGORIES for category, severity, _ in safety):
            reasons.append("high_risk_text")
        if any(category in BLOCKING_CATEGORIES for category, _, _ in safety):
            reasons.append("personal_information")
    language = tuple(language_rejections(normalized, simplified)) if policy.strict_chinese or collect_language else ()
    if policy.strict_chinese:
        reasons.extend(language)
    return TextValidationResult(normalized, tuple(reason for reason in reasons if reason not in ignored_rules), safety, language)
