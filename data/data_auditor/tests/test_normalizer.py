import pytest

from data_auditor.data_reader.normalizer import normalize_record, validate_normalizer_config
from data_auditor.data_reader.schemas import SCHEMA_VERSION, SourceRecord


def _normalize(raw, **source):
    record = SourceRecord('demo', '/corpus/source.jsonl', 7, raw)
    return normalize_record(record, source)


def test_qa_prompt_and_explicit_mapping_share_the_standard_shape():
    question = ' \u3000Ｑ\r\n中文\u200b\x00  '
    answer = ' 答复e\u0301。 '
    first = _normalize({'question': question, 'answer': answer})
    second = _normalize({'prompt': question, 'response': answer})
    third = _normalize(
        {'data': {'ask': question}, 'reply': answer, 'unmapped': {'id': 123}},
        field_mapping={'data.ask': 'question', 'reply': 'answer'},
        source_metadata={'license': 'example'},
    )

    for result in (first, second, third):
        assert result.success
        assert result.sample.schema_version == SCHEMA_VERSION
        assert result.sample.sample_type == 'single'
        assert result.sample.sample_id == result.record.sample_id
        assert result.sample.source_record == 7
        assert result.sample.source_file == '/corpus/source.jsonl'
        assert result.sample.source_id == 'demo'
        assert [(message.role, message.text) for message in result.sample.messages] == [
            ('user', question), ('assistant', answer),
        ]
    assert third.sample.raw_fields['unmapped'] == {'id': 123}
    assert third.sample.metadata['source_metadata'] == {'license': 'example'}


def test_normalizes_multi_turn_messages_in_original_order_and_retains_role_metadata():
    result = _normalize(
        {'turns': [
            {'speaker': 'system', 'body': ' instruction ', 'details': {'id': 4}},
            {'speaker': '访客', 'body': '问题一'},
            {'speaker': 'assistant', 'body': '答复一'},
            {'speaker': 'tool', 'body': '工具结果'},
            {'speaker': '访客', 'body': '问题二'},
            {'speaker': 'assistant', 'body': '答复二'},
            {'speaker': 'reviewer', 'body': 'review'},
        ]},
        field_mapping={'turns': 'messages', 'speaker': 'messages.role', 'body': 'messages.text', 'details': 'messages.metadata'},
        role_mapping={'访客': 'user', 'reviewer': 'reviewer'},
    )

    assert result.success and result.sample.sample_type == 'multi'
    assert [message.role for message in result.sample.messages] == [
        'system', 'user', 'assistant', 'tool', 'user', 'assistant', 'reviewer',
    ]
    assert [message.text for message in result.sample.messages] == [
        ' instruction ', '问题一', '答复一', '工具结果', '问题二', '答复二', 'review',
    ]
    assert result.sample.messages[0].metadata['source_metadata'] == {'id': 4}
    assert result.sample.messages[1].metadata['raw_role'] == '访客'


def test_distinguishes_role_and_text_states_with_unknown_boundary():
    result = _normalize({'messages': [
        {'content': None},
        {'role': None, 'content': ''},
        {'role': '', 'content': ' '},
        {'role': '无法判断'},
        {'role': 'developer', 'content': 17},
    ]})

    assert result.success
    assert result.sample.sample_type == 'unknown'
    assert [message.role for message in result.sample.messages] == ['unknown'] * 4 + ['developer']
    assert [(message.metadata['role_state'], message.metadata['text_state']) for message in result.sample.messages] == [
        ('missing', 'null'), ('null', 'empty'), ('empty', 'present'), ('unknown', 'missing'), ('known', 'invalid'),
    ]
    assert [message.text for message in result.sample.messages] == [None, '', ' ', None, None]
    assert 'unknown_boundary' in result.issues
    assert result.sample.raw_fields['messages'][-1]['content'] == 17


def test_missing_reply_is_marked_and_configured_sample_type_is_retained():
    result = _normalize({'question': '问题', 'answer': None}, sample_type='single')
    assert result.success and result.sample.sample_type == 'single'
    assert result.issues == ('null_text', 'missing_reply')
    assert [(message.role, message.text) for message in result.sample.messages] == [('user', '问题'), ('assistant', None)]


def test_raw_plain_text_keeps_whitespace_and_marks_role_missing():
    result = _normalize(' \n\r\t\ufeff ')
    assert result.success
    assert result.sample.sample_type == 'unknown'
    assert result.sample.messages[0].text == ' \n\r\t\ufeff '
    assert result.issues == ('missing_role', 'unknown_boundary')


def test_unmappable_sample_retains_raw_and_explicit_failure():
    raw = {'payment': 'arbitrary', 'messages': [{'role': 'user', 'content': {'nested': 'text'}}]}
    result = _normalize(raw)
    assert result.success is False
    assert result.sample is None
    assert result.errors == ('No mapped text fields contain text',)
    assert 'invalid_text' in result.issues
    assert result.record.raw is raw


def test_explicit_message_mapping_precedes_generic_mapping():
    result = _normalize(
        {'messages': [{'speaker': 'tool', 'role_override': 'developer', 'content': '开发消息'}]},
        field_mapping={'speaker': 'role', 'role_override': 'messages.role'},
    )
    assert result.sample.messages[0].role == 'developer'


@pytest.mark.parametrize('raw,mapping,expected', [
    ({'body': '正文\ufffd', 'prompt': '标签', 'response': '摘要'}, {'body': 'text'},
     [('unknown', '正文\ufffd')]),
    ({'messages': None, 'q': '问', 'answer': '答'}, {'q': 'question'},
     [('user', '问'), ('assistant', '答')]),
    ({'messages': [{'role': 'user', 'content': '无关'}], 'q': '问', 'a': '答'},
     {'q': 'question', 'a': 'answer'}, [('user', '问'), ('assistant', '答')]),
    ({'messages': None, 'question': None, 'answer': None, 'text': '原文'}, {},
     [('unknown', '原文')]),
    ({'messages': None, 'conversations': [
        {'role': None, 'from': 'human', 'text': None, 'value': '请问'},
        {'from': 'gpt', 'value': '请讲'},
    ]}, {}, [('user', '请问'), ('assistant', '请讲')]),
])
def test_content_selection_respects_mapping_and_nullable_columns(raw, mapping, expected):
    result = _normalize(raw, field_mapping=mapping)
    assert result.success
    assert [(m.role, m.text) for m in result.sample.messages] == expected


@pytest.mark.parametrize('raw', [{'body': None}, {}])
def test_missing_explicit_content_does_not_audit_unrelated_metadata(raw):
    result = _normalize({**raw, 'prompt': '标签', 'response': '摘要'}, field_mapping={'body': 'text'})
    assert not result.success


def test_string_lists_require_explicit_turn_order_and_preserve_unanswered_tail():
    turns = ['一问', '一答', '新问题\n  保留缩进']
    assert all(m.role == 'unknown' for m in _normalize(turns).sample.messages)
    for raw in (turns, {'turns': turns, 'text': '扁平文本'}):
        result = _normalize(raw, record_type='dialogue_turns', field_mapping={'turns': 'messages'})
        assert [(m.role, m.text) for m in result.sample.messages] == list(zip(
            ['user', 'assistant', 'user'], turns, strict=True))
        assert result.issues == ('missing_reply',)


@pytest.mark.parametrize('roles,issues', [
    (['assistant', 'user'], ('missing_question', 'missing_reply')),
    (['user', 'user', 'assistant'], ('missing_reply',)),
    (['user', 'assistant', 'user'], ('missing_reply',)),
    (['user', 'assistant', 'assistant'], ('missing_question',)),
    (['system', 'user', 'assistant', 'tool', 'assistant'], ()),
    (['developer', 'user', 'assistant', 'user', 'assistant'], ()),
])
def test_pair_rule_uses_boundaries_not_just_role_presence(roles, issues):
    from data_auditor.rules.dataset import DIALOGUE_PAIR

    result = _normalize({'messages': [{'role': role, 'content': '句子'} for role in roles]})
    assert result.issues == issues
    assert DIALOGUE_PAIR.evaluate(result.sample).status == ('hit' if issues else 'pass')


def test_blank_answer_is_not_an_inferred_pair():
    result = _normalize({'question': '原问题', 'answer': ' \t　'})
    assert result.sample.sample_type == 'unknown'
    assert result.sample.messages[-1].text == ' \t　'
    assert 'missing_reply' in result.issues


def test_explicit_qa_fields_define_roles_and_keep_raw_sample_id_internal():
    result = _normalize({'question': '原文', 'answer': '答复', 'original_id': 'corpus-secret-0001'},
                        field_mapping={'original_id': 'sample_id'}, role_mapping={'user': 'custom'})

    assert [message.role for message in result.sample.messages] == ['user', 'assistant']
    assert result.sample.metadata['source_sample_id'] == 'corpus-secret-0001'
    assert result.sample.sample_id != result.sample.metadata['source_sample_id']


@pytest.mark.parametrize('source, field', [
    ({'field_mapping': ['bad']}, 'field_mapping'),
    ({'field_mapping': {'question': 'typo'}}, 'field_mapping'),
    ({'role_mapping': {'user': None}}, 'role_mapping'),
    ({'sample_type': 'invalid'}, 'sample_type'),
])
def test_rejects_invalid_normalizer_configuration(source, field):
    with pytest.raises(ValueError, match=field):
        validate_normalizer_config(source)
