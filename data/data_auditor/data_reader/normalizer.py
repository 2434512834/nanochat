"""Map source fields to conversation messages without editing text."""

from typing import Any, Mapping, cast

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


def validate_normalizer_config(source: Mapping[str, Any]) -> None:
    """Validate source settings before reading records."""
    _normalizer_config(source)


def normalize_record(record: SourceRecord, source: Mapping[str, Any]) -> NormalizationResult:
    if record.read_error is not None:
        return NormalizationResult(record, errors=(record.read_error,))

    mapping, role_mapping, configured_type = _normalizer_config(source)

    raw = record.raw
    fields = _fields(raw, mapping, _SAMPLE_FIELDS) if isinstance(raw, Mapping) else {}
    raw_fields = raw if isinstance(raw, Mapping) else {'raw': raw}
    issues: list[str] = []
    if 'messages' in fields or isinstance(raw, (list, tuple)):
        messages = _normalize_messages(fields.get('messages', raw), mapping, role_mapping, issues)
    elif 'question' in fields or 'answer' in fields:
        messages = [
            _message(role, fields[field], _MISSING, {}, issues)
            for field, role in (('question', 'user'), ('answer', 'assistant'))
            if field in fields
        ]
    elif 'text' in fields or isinstance(raw, str):
        messages = [
            _message(fields.get('role', _MISSING), fields.get('text', raw), _MISSING, role_mapping, issues)
        ]
    else:
        messages = []
        issues.append('unmapped_record')

    users = sum(message.role == 'user' and message.text is not None for message in messages)
    assistants = sum(message.role == 'assistant' and message.text is not None for message in messages)
    if users and not assistants:
        issues.append('missing_reply')
    if assistants and not users:
        issues.append('missing_question')
    if any(message.role == 'unknown' for message in messages) or (messages and not users and not assistants):
        issues.append('unknown_boundary')

    record_type = fields.get('sample_type', 'unknown')
    if record_type not in ('single', 'multi', 'unknown'):
        issues.append('invalid_sample_type')
        record_type = 'unknown'
    sample_type = configured_type if configured_type != 'unknown' else record_type
    if sample_type == 'unknown' and users and assistants:
        sample_type = 'single' if users == assistants == 1 else 'multi'

    issue_codes = tuple(dict.fromkeys(issues))
    if not any(message.text is not None for message in messages):
        return NormalizationResult(record, errors=('No mapped text fields contain text',), issues=issue_codes)

    metadata = {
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
    mapping = _string_mapping(source, 'field_mapping')
    for target in mapping.values():
        if target in _SAMPLE_FIELDS:
            continue
        if target.startswith('messages.') and target.removeprefix('messages.') in _MESSAGE_FIELDS:
            continue
        raise ValueError('field_mapping contains an unknown standard field')
    role_mapping = _string_mapping(source, 'role_mapping')
    sample_type = source.get('sample_type', 'unknown')
    if sample_type not in ('single', 'multi', 'unknown'):
        raise ValueError('sample_type must be single, multi, or unknown')
    return mapping, role_mapping, sample_type


def _fields(raw, mapping, aliases) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    configured = set()
    for original, target in mapping.items():
        if target not in aliases:
            continue
        configured.add(target)
        value = _lookup(raw, original)
        if value is not _MISSING:
            fields.setdefault(target, value)
    for target, names in aliases.items():
        if target not in configured:
            for name in names:
                if name in raw:
                    fields[target] = raw[name]
                    break
    return fields


def _lookup(raw, name):
    if name in raw:
        return raw[name]
    value = raw
    for key in name.split('.'):
        if not isinstance(value, Mapping) or key not in value:
            return _MISSING
        value = value[key]
    return value
