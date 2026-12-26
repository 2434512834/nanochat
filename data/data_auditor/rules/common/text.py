"""High-confidence text signals, without editing the sample."""

from data.text_signals import count_control_characters, has_visible_text

from .. import Rule, finding


def _empty_text(sample):
    empty = not any(message.text and has_visible_text(message.text) for message in sample.messages)
    return finding(sample, "empty_text", "hit" if empty else "pass")


def _unicode_integrity(sample):
    replacements = controls = surrogates = 0
    for message in sample.messages:
        if message.text is not None:
            replacements += message.text.count("\ufffd")
            controls += count_control_characters(message.text)
            surrogates += sum("\ud800" <= char <= "\udfff" for char in message.text)
    metrics = {"replacement_characters": replacements, "control_characters": controls,
               "surrogates": surrogates}
    return finding(sample, "unicode_integrity", "hit" if any(metrics.values()) else "pass", metrics=metrics)


DEFAULT_RULES = (
    Rule("empty_text", "空白文本", "common", "2", _empty_text),
    Rule("unicode_integrity", "Unicode 完整性", "common", "1", _unicode_integrity),
)
