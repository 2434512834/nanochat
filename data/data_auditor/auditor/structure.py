"""Bounded, per-source field and turn counts. Never retain text values."""

import json
from collections import Counter, defaultdict
from collections.abc import Mapping

from data.text_fields import lookup_field
from data.text_signals import has_visible_text

_MISSING = object()


def _column_state(value, dialogue):
    if value is _MISSING:
        return 'missing'
    if value is None:
        return 'null'
    if dialogue:
        return 'array' if isinstance(value, (list, tuple)) and all(isinstance(t, str) for t in value) else 'invalid'
    if not isinstance(value, str):
        return 'invalid'
    return 'visible' if has_visible_text(value) else 'blank'


class SourceStructure:
    def __init__(self):
        self.fields = defaultdict(Counter)
        self.column_states = defaultdict(Counter)
        self.truncated = False
        self.layouts = Counter()
        self.by_type = Counter()
        self.roles = Counter()
        self.message_counts = Counter()
        self.issues = Counter()
        self.rule_hits = Counter()

    def _visit(self, value, path='$', depth=0):
        if depth > 6 or len(path) > 256 or (len(self.fields) >= 128 and path not in self.fields):
            self.truncated = True
            return
        counts = self.fields[path]
        if isinstance(value, Mapping):
            counts['object'] += 1
            for key, child in value.items():
                suffix = '.' + key if key.isidentifier() else '[' + json.dumps(key, ensure_ascii=False) + ']'
                self._visit(child, path + suffix, depth + 1)
        elif isinstance(value, (list, tuple)):
            counts['array'] += 1
            for item in value:
                self._visit(item, path + '[]', depth + 1)
        else:
            counts['null' if value is None else type(value).__name__] += 1

    def observe(self, normalized, source):
        # Unmapped records provide the field names needed to correct the mapping.
        raw = normalized.record.raw
        self._visit(raw)
        if 'text_columns' in source and source['format'].lower() not in ('txt', 'code'):
            dialogue = source.get('record_type') == 'dialogue_turns'
            for name in source['text_columns']:
                if len(name) > 256 or (len(self.column_states) >= 128 and name not in self.column_states):
                    self.truncated = True
                    continue
                value = lookup_field(raw, name, _MISSING) if isinstance(raw, Mapping) else _MISSING
                self.column_states[name][_column_state(value, dialogue)] += 1
        self.issues.update(normalized.issues)
        sample = normalized.sample
        if sample is not None:
            self.layouts[sample.metadata['layout']] += 1
            self.by_type[sample.sample_type] += 1
            self.roles.update(message.role for message in sample.messages)
            size = len(sample.messages)
            self.message_counts[str(size) if size <= 32 else '33+'] += 1

    def to_dict(self):
        return {
            'fields': dict(self.fields), 'fields_truncated': self.truncated,
            **({'column_states': dict(self.column_states)} if self.column_states else {}),
            'layouts': self.layouts, 'by_type': self.by_type,
            'roles': self.roles, 'message_counts': self.message_counts,
            'issues': self.issues, 'rule_hits': self.rule_hits,
        }
