"""Extract final answers and vote over independently generated completions."""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass

from nanochat.post_training.reasoning import parse_reasoning_trace

DEFAULT_SAMPLES = 5
DEFAULT_MIN_AGREEMENT = 0.6
DEFAULT_TEMPERATURE = 0.7
DEFAULT_SEED = 42
MIN_SAMPLES = 2
MAX_SAMPLES = 8

_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)
_ANSWER_BLOCK = re.compile(r"<answer>((?:(?!</?(?:answer|think)>).)*)</answer>", re.DOTALL)
_MARKER = re.compile(r"^[^\S\n]*(?:最终答案|答案|Final Answer|Answer)[^\S\n]*[:：]", re.I | re.M)
_REASONING_TAG = re.compile(r"</?(?:answer|think)(?=>|\s|\Z)")
_OUTER_BLANK_LINES = re.compile(r"\A(?:[^\S\n]*\n)+|(?:\n[^\S\n]*)+\Z")


def _validate_min_agreement(min_agreement):
    if (
        isinstance(min_agreement, bool)
        or not isinstance(min_agreement, (int, float))
        or not 0.0 <= min_agreement <= 1.0
    ):
        raise ValueError("self-consistency min_agreement must be within [0, 1]")


def validate_self_consistency(num_samples, min_agreement, temperature):
    if type(num_samples) is not int or not MIN_SAMPLES <= num_samples <= MAX_SAMPLES:
        raise ValueError(f"self-consistency num_samples must be between {MIN_SAMPLES} and {MAX_SAMPLES}")
    _validate_min_agreement(min_agreement)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError("self-consistency requires a finite temperature greater than 0")


def _trim_answer(answer):
    answer = answer.replace("\r\n", "\n").replace("\r", "\n")
    answer = _OUTER_BLANK_LINES.sub("", answer)
    # Keep first-line indentation in code, including unfenced answers.
    if answer.strip() and ("\n" in answer or answer.startswith(("    ", "\t"))):
        return answer
    return answer.strip()


def normalize_answer_key(answer):
    """Normalize Unicode and outer padding, preserving internal spacing and case."""
    return unicodedata.normalize("NFC", _trim_answer(answer))


def extract_answer_for_vote(text):
    """Return (answer, extraction mode), or (None, None) for empty/malformed output."""
    if not text or not text.strip():
        return None, None
    trace = parse_reasoning_trace(text, require_thinking=False)
    visible = text if trace.valid else _THINK_BLOCK.sub("\n", text)
    tagged_answers = _ANSWER_BLOCK.findall(visible)
    for tagged in reversed(tagged_answers):
        if answer := _trim_answer(tagged):
            return answer, "answer_tag"
    visible = visible.replace("\r\n", "\n").replace("\r", "\n")
    markers = list(_MARKER.finditer(visible))
    if markers:
        answer = _trim_answer(visible[markers[-1].end():])
        if answer and not _REASONING_TAG.search(answer):
            return answer, "answer_marker"
        return None, None
    if not visible.strip() or _REASONING_TAG.search(visible):
        return None, None
    return _trim_answer(text), "full_response"


@dataclass(frozen=True)
class SelfConsistencyResult:
    answer: str | None
    selected_index: int | None
    sample_count: int
    valid_sample_count: int
    invalid_sample_count: int
    truncated_sample_count: int
    winning_count: int
    agreement_rate: float
    min_agreement: float
    consensus: bool
    answer_extraction_mode: str | None

    def metadata(self):
        fields = asdict(self)
        del fields["answer"]
        return {"enabled": True, **fields}


def aggregate_self_consistency(completions, *, min_agreement=DEFAULT_MIN_AGREEMENT):
    """Vote on completed responses. A None entry represents a truncated sample."""
    _validate_min_agreement(min_agreement)
    votes = Counter()
    first_by_key = {}
    truncated_count = 0
    for index, completion in enumerate(completions):
        if completion is None:
            truncated_count += 1
            continue
        answer, mode = extract_answer_for_vote(completion)
        if answer is not None:
            key = normalize_answer_key(answer)
            votes[key] += 1
            first_by_key.setdefault(key, (index, answer, mode))

    sample_count = len(completions)
    valid_count = sum(votes.values())
    if votes:
        winner, winning_count = votes.most_common(1)[0]
        selected_index, answer, mode = first_by_key[winner]
        agreement = winning_count / sample_count
    else:
        selected_index, answer, mode = None, None, None
        winning_count, agreement = 0, 0.0
    return SelfConsistencyResult(
        answer=answer,
        selected_index=selected_index,
        sample_count=sample_count,
        valid_sample_count=valid_count,
        invalid_sample_count=sample_count - valid_count,
        truncated_sample_count=truncated_count,
        winning_count=winning_count,
        agreement_rate=agreement,
        min_agreement=min_agreement,
        consensus=winning_count > 0 and agreement >= min_agreement,
        answer_extraction_mode=mode,
    )
