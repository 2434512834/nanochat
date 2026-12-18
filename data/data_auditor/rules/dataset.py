"""Rules that apply only to a dataset with an explicit schema contract."""

from . import Rule, finding


def _dialogue_pair(sample):
    roles = {message.role for message in sample.messages if message.text and message.text.strip()}
    return finding(sample, "dialogue_pair", "pass" if {"user", "assistant"} <= roles else "hit")


DIALOGUE_PAIR = Rule("dialogue_pair", "用户与助手字段完整性", "common", "1", _dialogue_pair)
REQUIRED_FIELDS_ID = "required_fields"


def required_fields_rule(fields):
    def evaluate(sample):
        values = (sample.raw_fields.get(field) for field in fields)
        missing = sum(value is None or isinstance(value, str) and not value.strip() for value in values)
        return finding(sample, REQUIRED_FIELDS_ID, "hit" if missing else "pass",
                       metrics={"missing_required_fields": missing})

    return Rule(REQUIRED_FIELDS_ID, "数据集必需字段", "common", "1", evaluate)
