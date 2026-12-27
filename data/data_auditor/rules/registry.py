"""Compose universal and per-source rules without involving file readers."""

from .code import PYTHON_SYNTAX
from .common.text import DEFAULT_RULES
from .dataset import DIALOGUE_PAIR, PREFERENCE_INTEGRITY, REQUIRED_FIELDS_ID, required_fields_rule


OPTIONAL_RULES = {rule.rule_id: rule for rule in (PYTHON_SYNTAX, DIALOGUE_PAIR, PREFERENCE_INTEGRITY)}
RULES = (*DEFAULT_RULES, *OPTIONAL_RULES.values())
RULE_IDS = frozenset(rule.rule_id for rule in RULES) | {REQUIRED_FIELDS_ID}


def rules_for_source(source, *, rules=None, rule_ids=None):
    extra = source.get("audit_rules", [])
    fields = source.get("required_fields", [])
    for name, values in (("audit_rules", extra), ("required_fields", fields)):
        if (not isinstance(values, list) or any(not isinstance(value, str) or not value.strip()
                                               for value in values)
                or len(values) != len(set(values))):
            raise ValueError(f"{name} 必须为不重复的非空字符串列表")
    unknown = set(extra) - OPTIONAL_RULES.keys()
    if unknown:
        raise ValueError(f"数据集专项规则未注册：{', '.join(sorted(unknown))}")
    if rules is not None:
        return tuple(rules)
    selected = (*DEFAULT_RULES, *(OPTIONAL_RULES[name] for name in extra))
    if fields:
        selected += (required_fields_rule(tuple(fields)),)
    return tuple(rule for rule in selected if rule_ids is None or rule.rule_id in rule_ids)
