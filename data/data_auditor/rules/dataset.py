"""Rules that apply only to a dataset with an explicit schema contract."""

from data.text_signals import count_control_characters, has_visible_text
from data.parquet.quality import normalized_hash

from . import Rule, finding


def _dialogue_pair(sample):
    roles = {message.role for message in sample.messages if message.text and has_visible_text(message.text)}
    incomplete = {"missing_question", "missing_reply", "unknown_boundary"}.intersection(sample.issues)
    valid = {"user", "assistant"} <= roles and not incomplete
    return finding(sample, "dialogue_pair", "pass" if valid else "hit")


DIALOGUE_PAIR = Rule("dialogue_pair", "用户与助手问答完整性", "common", "4", _dialogue_pair)
REQUIRED_FIELDS_ID = "required_fields"


def required_fields_rule(fields):
    def evaluate(sample):
        values = (sample.raw_fields.get(field) for field in fields)
        missing = sum(value is None or isinstance(value, str) and not has_visible_text(value) for value in values)
        return finding(sample, REQUIRED_FIELDS_ID, "hit" if missing else "pass",
                       metrics={"missing_required_fields": missing})

    return Rule(REQUIRED_FIELDS_ID, "数据集必需字段", "common", "2", evaluate)


def _preference(sample):
    fields = sample.raw_fields
    names = ("prompt", "chosen", "rejected")
    if not any(name in fields for name in ("chosen", "rejected")):
        return finding(sample, "preference_integrity", "not_applicable")
    values = [fields.get(name) for name in names]
    valid = [v for v in values if isinstance(v, str)]
    invalid = 3 - len(valid)
    blank = sum(not has_visible_text(v) for v in valid)
    unicode_errors = sum(bool(count_control_characters(v) or
                              any(ch == '\ufffd' or '\ud800' <= ch <= '\udfff' for ch in v))
                         for v in valid)
    chosen, rejected = values[1:]
    match = all(isinstance(v, str) and has_visible_text(v) for v in (chosen, rejected))
    normalizable = match and not any('\ud800' <= ch <= '\udfff' for v in (chosen, rejected) for ch in v)
    # Malformed negative examples are still inspected even when the normalizer
    # only selected the positive answer as its audit body.
    metrics = dict(invalid_columns=invalid, blank_columns=blank, unicode_columns=unicode_errors,
                   identical_raw=int(match and chosen == rejected),
                   identical_normalized=int(normalizable and normalized_hash(chosen) == normalized_hash(rejected)))
    return finding(sample, "preference_integrity", "hit" if any(metrics.values()) else "pass", metrics=metrics)


PREFERENCE_INTEGRITY = Rule("preference_integrity", "偏好数据三列完整性", "common", "1", _preference)
