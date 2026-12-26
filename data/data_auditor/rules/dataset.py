"""Rules that apply only to a dataset with an explicit schema contract."""

from data.text_signals import has_visible_text

from . import Rule, finding


def _dialogue_pair(sample):
    roles = {message.role for message in sample.messages if message.text and has_visible_text(message.text)}
    incomplete = {"missing_question", "missing_reply", "unknown_boundary"}.intersection(sample.issues)
    valid = {"user", "assistant"} <= roles and not incomplete
    return finding(sample, "dialogue_pair", "pass" if valid else "hit")


DIALOGUE_PAIR = Rule("dialogue_pair", "用户与助手问答完整性", "common", "3", _dialogue_pair)
REQUIRED_FIELDS_ID = "required_fields"


def required_fields_rule(fields):
    def evaluate(sample):
        values = (sample.raw_fields.get(field) for field in fields)
        missing = sum(value is None or isinstance(value, str) and not has_visible_text(value) for value in values)
        return finding(sample, REQUIRED_FIELDS_ID, "hit" if missing else "pass",
                       metrics={"missing_required_fields": missing})

    return Rule(REQUIRED_FIELDS_ID, "数据集必需字段", "common", "2", evaluate)
