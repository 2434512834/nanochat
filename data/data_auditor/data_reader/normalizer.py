"""Map source fields to conversation messages without editing text."""

from collections.abc import Mapping
from typing import Any, cast

from data.text_fields import join_text_fields, lookup_field, text_fields
from data.text_signals import has_visible_text

from .schemas import Message, NormalizationResult, NormalizedSample, SampleType, SourceRecord

_MISSING = object()
_ROLE_ALIASES = {
    'user': 'user',
    'assistant': 'assistant',
    'system': 'system',
    'developer': 'developer',
    'tool': 'tool',
    'function': 'tool',
    'human': 'user',
    'gpt': 'assistant',
}
_MESSAGE_FIELDS = {
    'role': ('role', 'from'),
    'text': ('text', 'content', 'value'),
    'metadata': ('metadata',),
}
_SAMPLE_FIELDS = {
    'question': ('question', 'prompt'),
    'answer': ('answer', 'response'),
    'messages': ('messages', 'conversations'),
    'sample_type': ('sample_type',),
    'sample_id': ('sample_id', 'id'),
    **_MESSAGE_FIELDS,
}
_CONTENT_GROUPS = (('messages',), ('question', 'answer'), ('text',))


def _content_group(fields, mapping):
    # A declared content column must not be shadowed by unrelated aliases.
    # Parquet union schemas may also pad the other layouts with nulls.
    if not fields:
        return None
    targets = set(mapping.values())
    groups = [group for group in _CONTENT_GROUPS if targets.intersection(group)] or _CONTENT_GROUPS
    for group in groups:
        if any(fields.get(key) is not None for key in group):
            return group[0]
    # If every layout is null, report the null text itself before treating
    # an unused null messages column as a malformed conversation.
    for group in reversed(groups):
        if any(key in fields for key in group):
            return group[0]
    return None


def validate_normalizer_config(source: Mapping[str, Any]) -> None:
    """Validate source settings before reading records."""
    _normalizer_config(source)


def normalize_record(record: SourceRecord, source: Mapping[str, Any]) -> NormalizationResult:
    if record.read_error is not None:
        return NormalizationResult(record, errors=(record.read_error,))

    mapping, role_mapping, configured_type, columns = _normalizer_config(source)

    raw = record.raw
    if (mapping and not isinstance(raw, Mapping)
            and source.get('format', '').lower() in ('json', 'jsonl', 'ndjson')
            and source.get('record_type') != 'dialogue_turns'):
        # A list of message objects may use a per-message role/text mapping.
        # A bare string or string list cannot supply named corpus columns.
        targets = set(mapping.values())
        message_objects = isinstance(raw, (list, tuple)) and raw and all(isinstance(item, Mapping) for item in raw)
        if targets.intersection(('question', 'answer')) or ('text' in targets and not message_objects):
            return NormalizationResult(record, errors=('Missing mapped fields',), issues=('unmapped_record',))
    fields = _fields(raw, mapping, _SAMPLE_FIELDS) if isinstance(raw, Mapping) else {}
    raw_fields = raw if isinstance(raw, Mapping) else {'raw': raw}
    issues: list[str] = []
    dialogue = source.get('record_type') == 'dialogue_turns'
    if columns:
        if not isinstance(raw, Mapping):
            return NormalizationResult(record, errors=('Missing configured text field',), issues=('unmapped_record',))
        try:
            if dialogue or 'text_field' in source:
                fields['text'] = lookup_field(raw, columns[0])
            else:
                fields['text'] = join_text_fields(raw, columns)
        except ValueError as exc:
            return NormalizationResult(record, errors=(str(exc),), issues=('unmapped_record',))
        content = 'text'
    else:
        content = _content_group(fields, mapping)
    if dialogue:
        layout = 'dialogue_turns'
        # Match the converter's selected list even when unrelated question,
        # prompt or messages columns are present in the same record.
        turns = raw
        if isinstance(raw, Mapping):
            if columns or 'messages' in mapping.values() or 'text' in mapping.values():
                turns = fields.get(content)
            else:
                turns = raw.get('text', fields.get('messages'))
        if not isinstance(turns, (tuple, list)) or not all(isinstance(turn, str) for turn in turns):
            return NormalizationResult(record, errors=('Expected a list of strings',), issues=('invalid_turns',))
        messages = [
            _message('user' if i % 2 == 0 else 'assistant', turn, _MISSING, {}, issues)
            for i, turn in enumerate(turns)
        ]
        if not messages:
            issues.append('empty_messages')
    elif content == 'messages' or isinstance(raw, (list, tuple)):
        layout = 'messages'
        messages = _normalize_messages(fields.get('messages', raw), mapping, role_mapping, issues)
    elif content == 'question':
        layout = 'question_answer'
        messages = [
            _message(role, fields[field], _MISSING, {}, issues)
            for field, role in (('question', 'user'), ('answer', 'assistant'))
            if field in fields
        ]
    elif content == 'text' or isinstance(raw, str):
        layout = 'text'
        messages = [
            _message(fields.get('role', _MISSING), fields.get('text', raw), _MISSING, role_mapping, issues)
        ]
    else:
        return NormalizationResult(record, errors=('No mapped text fields contain text',), issues=('unmapped_record',))

    pairs = _count_pairs(messages, issues)

    record_type = fields.get('sample_type')
    if record_type is None:
        record_type = 'unknown'
    if record_type not in ('single', 'multi', 'unknown'):
        issues.append('invalid_sample_type')
        record_type = 'unknown'
    sample_type = configured_type if configured_type != 'unknown' else record_type
    if sample_type == 'unknown' and pairs:
        sample_type = 'single' if pairs == 1 else 'multi'

    issue_codes = tuple(dict.fromkeys(issues))
    if not any(message.text is not None for message in messages):
        return NormalizationResult(record, errors=('No mapped text fields contain text',), issues=issue_codes)

    metadata = {
        'layout': layout,
        'source_metadata': source.get('source_metadata', {}),
        'record_metadata': fields.get('metadata', {}),
    }
    if 'sample_id' in fields:
        metadata['source_sample_id'] = fields['sample_id']
    sample = NormalizedSample(
        sample_id=record.sample_id,
        source_id=record.source_id,
        source_file=record.source_file,
        source_record=record.source_record,
        sample_type=cast(SampleType, sample_type),
        messages=tuple(messages),
        metadata=metadata,
        raw_fields=raw_fields,
        issues=issue_codes,
    )
    return NormalizationResult(record, sample, issues=issue_codes)


def _count_pairs(messages, issues):
    """Count answered prompts without turning a tool continuation into a new pair."""
    pairs = 0
    pending = False
    previous = None
    for message in messages:
        role = message.role
        if role == 'unknown':
            issues.append('unknown_boundary')
        if role in ('user', 'assistant'):
            if not message.text or not has_visible_text(message.text):
                if role == 'user' and pending:
                    issues.append('missing_reply')
                issues.append('missing_question' if role == 'user' else 'missing_reply')
                pending = False
            elif role == 'user':
                if pending:
                    issues.append('missing_reply')
                pending = True
            elif pending:
                pairs += 1
                pending = False
            elif not (previous == 'tool' and pairs):
                issues.append('missing_question')
        previous = role
    if pending:
        issues.append('missing_reply')
    if messages and not any(m.role in ('user', 'assistant') for m in messages):
        issues.append('unknown_boundary')
    return pairs


def _normalize_messages(raw, mapping, role_mapping, issues) -> list[Message]:
    if not isinstance(raw, (tuple, list)):
        issues.append('invalid_messages_type')
        return []
    if not raw:
        issues.append('empty_messages')

    messages = []
    # More specific message mappings take precedence over general field names.
    message_mapping = {
        **{key: target.removeprefix('messages.') for key, target in mapping.items() if target.startswith('messages.')},
        **{key: target for key, target in mapping.items() if not target.startswith('messages.')},
    }
    for item in raw:
        if isinstance(item, Mapping):
            fields = _fields(item, message_mapping, _MESSAGE_FIELDS)
            messages.append(_message(
                fields.get('role', _MISSING), fields.get('text', _MISSING), fields.get('metadata', _MISSING),
                role_mapping, issues,
            ))
        elif isinstance(item, str):
            messages.append(_message(_MISSING, item, _MISSING, role_mapping, issues))
        else:
            issues.append('invalid_message_type')
            messages.append(_message(_MISSING, _MISSING, _MISSING, role_mapping, issues))
    return messages


def _message(role, text, metadata, role_mapping, issues) -> Message:
    details = {} if metadata is _MISSING else {'source_metadata': metadata}
    normalized_role = 'unknown'
    if role is _MISSING:
        role_state = 'missing'
    elif role is None:
        role_state = 'null'
    elif role == '':
        role_state = 'empty'
    else:
        if isinstance(role, str):
            normalized_role = role_mapping.get(role, _ROLE_ALIASES.get(role.lower(), 'unknown'))
        role_state = 'unknown' if normalized_role == 'unknown' else 'known'
    if role_state != 'known':
        issues.append(f'{role_state}_role')
    if role is not _MISSING:
        details['raw_role'] = role
    details['role_state'] = role_state

    if text is _MISSING:
        text_state = 'missing'
    elif text is None:
        text_state = 'null'
    elif not isinstance(text, str):
        text_state = 'invalid'
    else:
        text_state = 'present' if text else 'empty'
    if text_state != 'present':
        issues.append(f'{text_state}_text')
    details['text_state'] = text_state
    return Message(normalized_role, text if isinstance(text, str) else None, details)


def _string_mapping(source: Mapping[str, Any], name: str) -> Mapping[str, str]:
    mapping = source.get(name, {})
    if not isinstance(mapping, Mapping) or any(
        not isinstance(key, str) or not key or not isinstance(value, str) or not value.strip()
        for key, value in mapping.items()
    ):
        raise ValueError(f'{name} must map non-empty strings to non-empty strings')
    return mapping


def _normalizer_config(source):
    if source.get('record_type', 'text') not in ('text', 'dialogue_turns'):
        raise ValueError('record_type must be text or dialogue_turns')
    columns = ()
    if 'text_field' in source or 'text_columns' in source:
        columns = text_fields(source)
        if source.get('format', '').lower() in ('txt', 'code'):
            columns = ()
    mapping = _string_mapping(source, 'field_mapping')
    for target in mapping.values():
        if target in _SAMPLE_FIELDS:
            continue
        if target.startswith('messages.') and target.removeprefix('messages.') in _MESSAGE_FIELDS:
            continue
        raise ValueError('field_mapping contains an unknown standard field')
    mapped_layouts = [group for group in _CONTENT_GROUPS if set(mapping.values()).intersection(group)]
    if not columns and len(mapped_layouts) > 1:
        raise ValueError('field_mapping selects more than one record layout')
    if source.get('record_type') == 'dialogue_turns' and set(mapping.values()).intersection(('question', 'answer')):
        raise ValueError('dialogue_turns cannot use question/answer mappings')
    role_mapping = _string_mapping(source, 'role_mapping')
    sample_type = source.get('sample_type', 'unknown')
    if sample_type not in ('single', 'multi', 'unknown'):
        raise ValueError('sample_type must be single, multi, or unknown')
    return mapping, role_mapping, sample_type, columns


def _fields(raw, mapping, aliases) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    configured = set()
    for original, target in mapping.items():
        if target not in aliases:
            continue
        configured.add(target)
        value = lookup_field(raw, original, _MISSING)
        if value is not _MISSING:
            fields.setdefault(target, value)
    for target, names in aliases.items():
        if target not in configured:
            for name in names:
                if name in raw:
                    fields[target] = raw[name]
                    if raw[name] is not None:
                        break
    return fields
