"""Versioned format-control policy for training data admission."""

import re
import unicodedata
from dataclasses import dataclass

UNICODE_POLICY_VERSION = "nanochat.base_unicode_format_controls.v1"
_FORMAT_CONTROLS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_CONTROL_OR_SURROGATE = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_ALLOWED = {
    "\u200c": "preserves orthographic shaping in languages such as Persian",
    "\u200d": "preserves script shaping and joined Emoji sequences",
}


@dataclass(frozen=True)
class FormatControlFinding:
    codepoint: str
    name: str
    category: str
    severity: str
    allowed: bool
    offset: int
    reason: str


def invalid_control_codepoints(text, *, allow_cr=False):
    """Return distinct Cc/Cs code points outside the accepted whitespace."""
    allowed = "\t\n\r" if allow_cr else "\t\n"
    return {match.group() for match in _CONTROL_OR_SURROGATE.finditer(text) if match.group() not in allowed}


def iter_format_controls(text, *, allow_initial_bom=False):
    """Yield findings at zero-based Unicode code-point offsets."""
    for match in _FORMAT_CONTROLS.finditer(text):
        char = match.group()
        if allow_initial_bom and match.start() == 0 and char == "\ufeff":
            continue
        allowed = char in _ALLOWED
        yield FormatControlFinding(
            codepoint=f"U+{ord(char):04X}",
            name=unicodedata.name(char, "UNASSIGNED"),
            category=unicodedata.category(char),
            severity="review" if allowed else "high",
            allowed=allowed,
            offset=match.start(),
            reason=_ALLOWED.get(char, "format control is outside the training text allowlist"),
        )


class UnicodeFormatControlError(ValueError):
    def __init__(self, source, findings):
        self.findings = findings
        blocked = {item.codepoint: item.reason for item in findings if not item.allowed}
        details = ", ".join(f"{code}: {reason}" for code, reason in sorted(blocked.items()))
        super().__init__(f"{source} contains blocked Unicode format controls: {details}")
