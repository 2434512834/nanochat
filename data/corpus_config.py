"""Shared safe YAML reader for corpus structure and conversion settings."""

from collections.abc import Hashable

import yaml


class DuplicateConfigKey(yaml.YAMLError):
    def __init__(self, mark):
        self.problem_mark = mark
        super().__init__(f"duplicate YAML key at line {mark.line + 1}, column {mark.column + 1}")


class _CorpusLoader(yaml.SafeLoader):
    def compose_mapping_node(self, anchor):
        # Check each original mapping before SafeLoader expands << merges.
        # Explicit overrides of inherited defaults are valid.
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode):
                continue  # SafeLoader rejects unhashable keys during construction.
            if key.tag == "tag:yaml.org,2002:merge":
                value = ("<<",)
            elif key.tag == "tag:yaml.org,2002:value":
                value = key.value
            else:
                value = self.construct_object(key)
            if not isinstance(value, Hashable):
                raise yaml.constructor.ConstructorError(None, None, "invalid mapping key", key.start_mark)
            if value in seen:
                raise DuplicateConfigKey(key.start_mark)
            seen.add(value)
        return node


def load_corpus_config(stream):
    try:
        return yaml.load(stream, Loader=_CorpusLoader)
    except (ValueError, OverflowError):
        raise yaml.constructor.ConstructorError(None, None, "invalid YAML scalar value", None) from None
