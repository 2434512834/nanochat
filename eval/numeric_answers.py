"""Numeric syntax shared by generated-answer evaluation and rewards."""

import re
from decimal import Decimal, InvalidOperation


_TRANSLATION = str.maketrans({
    **{ord(chr(0xFF10 + digit)): str(digit) for digit in range(10)},
    ord("＋"): "+", ord("－"): "-", ord("−"): "-", ord("．"): ".", ord("，"): ",",
})
_GROUPED_DECIMAL = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+)(?:\.\d*)?")
# Consume a whole comma-delimited candidate before checking group lengths. A
# malformed grouping such as 1,00 must never expose 00 as the answer.
_NUMBER_CANDIDATE = re.compile(
    r"(?<![A-Za-z_\d.+-])(?<!\d,)"
    r"[-+]?(?:\d|\.\d)(?:\d|[.,]+(?=\d))*\.?(?:[eE][+-]?\d+)?"
    r"(?![A-Za-z_\d.+-]|,+\d)"
)
_PLAIN_DECIMAL = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
_GSM8K_LINE = re.compile(r"####[ \t]*(-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)")


def numeric_reference(value: str) -> Decimal:
    """Read a finite reference, including well-formed grouped decimals."""
    text = value.strip().translate(_TRANSLATION)
    if "," in text and _GROUPED_DECIMAL.fullmatch(text) is None:
        raise ValueError(f"Invalid numeric answer: {value!r}")
    try:
        result = Decimal(text.replace(",", ""))
    except InvalidOperation as error:
        raise ValueError(f"Invalid numeric answer: {value!r}") from error
    if not result.is_finite():
        raise ValueError(f"Invalid numeric answer: {value!r}")
    return result


def last_decimal(text: str) -> Decimal | None:
    """Read the final decimal candidate in prose for diagnostic scoring."""
    match = None
    for match in _NUMBER_CANDIDATE.finditer(text.translate(_TRANSLATION)):
        pass
    if match is None:
        return None
    candidate = match.group()
    if _PLAIN_DECIMAL.fullmatch(candidate) or _GROUPED_DECIMAL.fullmatch(candidate):
        return Decimal(candidate.replace(",", ""))
    return None


def gsm8k_final_answer(text: str) -> Decimal | None:
    """Read one marked decimal on the final nonempty line."""
    lines = text.strip().splitlines()
    if not lines or text.count("####") != 1:
        return None
    match = _GSM8K_LINE.fullmatch(lines[-1].strip())
    return Decimal(match.group(1).replace(",", "")) if match else None


def gsm8k_reference(text: str) -> Decimal:
    """Read a raw GSM8K solution or the bare number in a prepared suite."""
    candidate = text.strip()
    answer = gsm8k_final_answer(candidate)
    if answer is not None:
        return answer
    if _PLAIN_DECIMAL.fullmatch(candidate) or _GROUPED_DECIMAL.fullmatch(candidate):
        return Decimal(candidate.replace(",", ""))
    raise ValueError("GSM8K reference has no valid final numeric answer")
