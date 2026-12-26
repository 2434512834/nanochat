"""Follow hand-labelled records through structure inspection, rules and actual exports."""

import json
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data import cli
from data.data_auditor import audit
from data.data_auditor.data_reader.loader import iter_records as audit_records
from data.data_auditor.data_reader.normalizer import normalize_record
from data.dataset_reader import iter_records


@pytest.mark.parametrize('text,valid', [
    ('\u200b', False), ('\ufeff', False), (' \t\u200c\u200d　\ufeff', False),
    ('👩🏽\u200d💻', True), ('\u200b保留间隔\ufeff', True), ('می\u200cروم', True),
])
def test_invisible_only_is_empty_but_visible_text_roundtrips(tmp_path, capsys, text, valid):
    path = tmp_path / 'invisible.jsonl'
    path.write_text(json.dumps({'text': text}), encoding='utf-8')
    source = {'source_id': 'probe', 'path': str(path), 'format': 'jsonl'}
    view = _structure(tmp_path, capsys, [source])['probe']
    assert view['rule_hits'] == ({} if valid else {'empty_text': 1})
    row, = iter_records(path)
    assert row.text == (text if valid else None)
    assert bool(row.error) != valid
    assert row.raw['text'] == text


def test_invisible_python_source_is_empty_without_spurious_syntax_error(tmp_path, capsys):
    path = tmp_path / 'empty.py'
    path.write_text('\ufeff\t\u200b\u200c\n', encoding='utf-8')
    source = {'source_id': 'probe', 'path': str(path), 'format': 'code', 'audit_rules': ['python_syntax']}
    view = _structure(tmp_path, capsys, [source])['probe']
    assert view['rule_hits'] == {'empty_text': 1}


@pytest.mark.parametrize('extra,options', [
    ({'prompt': '无关标签'}, {}),
    ({'messages': ['另一个问题', '另一个回答']}, {}),
    ({'text': ['另一个问题', '另一个回答']}, {'text_field': 'payload.turns'}),
])
def test_dialogue_audit_and_conversion_select_same_array(tmp_path, extra, options):
    turns = ['第一行\n第二行', '按原样返回']
    raw = {'payload': {'turns': turns}} if options else {'text': turns}
    path = tmp_path / 'turns.jsonl'
    path.write_text(json.dumps({**raw, **extra}), encoding='utf-8')
    source = {'source_id': 'probe', 'path': path, 'format': 'jsonl', 'record_type': 'dialogue_turns', **options}
    record, = audit_records(source, base_dir=tmp_path)
    normalized = normalize_record(record, source)
    converted, = iter_records(path, source)
    assert normalized.success
    assert [m.text for m in normalized.sample.messages] == converted.turns == turns


@pytest.mark.parametrize('prefix', [b'\xef', b'\xef\xbb'])
@pytest.mark.parametrize('options', [{}, {'encoding': 'auto'}, {'encoding': 'utf-8-sig'}])
def test_truncated_utf8_bom_is_a_bad_record_not_an_empty_file(tmp_path, prefix, options):
    path = tmp_path / 'truncated.jsonl'
    path.write_bytes(prefix)
    source = {'source_id': 'probe', 'path': path, 'format': 'jsonl', **options}
    audited, = audit_records(source, base_dir=tmp_path)
    cleaned, = iter_records(path, options)
    assert audited.source_record == cleaned.position == 1
    assert audited.read_error == cleaned.error and 'encoding' in cleaned.error


@pytest.mark.parametrize('raw,options,expected', [
    ({'prompt': '干扰项', 'doc': {'body': '目标正文'}}, {'text_field': 'doc.body'}, '目标正文'),
    ({'text': '不能回退'}, {'text_field': 'doc.body'}, None),
    ('独立字符串没有指定列', {'text_field': 'doc.body'}, None),
    (['裸问', '裸答'], {'record_type': 'dialogue_turns', 'text_field': 'turns'}, None),
])
def test_explicit_field_contract_matches_audit(tmp_path, raw, options, expected):
    path = tmp_path / 'field.jsonl'
    path.write_text(json.dumps(raw), encoding='utf-8')
    source = {'source_id': 'probe', 'path': path, 'format': 'jsonl', **options}
    record, = audit_records(source, base_dir=tmp_path)
    result = normalize_record(record, source)
    converted, = iter_records(path, options)
    assert result.success == (converted.error is None) == (expected is not None)
    assert converted.text == expected
    if expected is not None:
        assert [m.text for m in result.sample.messages] == [expected]


def test_bare_string_cannot_bypass_preference_column_selection(tmp_path):
    path = tmp_path / 'mixed.json'
    path.write_text(json.dumps(['不应混入', {'prompt': '问题', 'chosen': '正例', 'rejected': '负例'}]),
                    encoding='utf-8')
    bad, good = iter_records(path, {'text_columns': ['prompt', 'chosen']})
    assert bad.error and not bad.fatal and bad.text is None
    assert good.text == '问题\n正例'


@pytest.mark.parametrize('extension,payload', [
    ('json', '[{"text":"甲"},{"text":"乙"}]'),
    ('jsonl', '{"text":"甲"}\r\n{"text":"乙"}'),
    ('ndjson', '{"text":"甲"}\r\n{"text":"乙"}'),
    ('csv', 'text,序号\r\n甲,1\r\n乙,2'),
    ('tsv', 'text\t序号\r\n甲\t1\r\n乙\t2'),
])
@pytest.mark.parametrize('encoding', ['utf-8', 'auto'])
def test_structured_bom_matches_cleaner(tmp_path, extension, payload, encoding):
    path = tmp_path / f'input.{extension}'
    path.write_bytes(payload.encode('utf-8-sig'))
    source = {'source_id': 'demo', 'path': path, 'format': extension, 'encoding': encoding}
    audited = list(audit_records(source, base_dir=tmp_path))
    cleaned = list(iter_records(path, {'encoding': encoding}))
    assert [(r.source_record, r.raw, r.read_error) for r in audited] == [
        (r.position, r.raw, None) for r in cleaned]
    assert [r.text for r in cleaned] == ['甲', '乙']


def _structure(tmp_path, capsys, sources, expected_exit=0):
    config = tmp_path / 'sources.yaml'
    config.write_text(json.dumps({'sources': sources}), encoding='utf-8')
    output = tmp_path / 'unused'
    assert audit.main(['--config', str(config), '--structure', '--output-dir', str(output)]) == expected_exit
    assert not output.exists()
    return json.loads(capsys.readouterr().out)


def test_json_suffix_with_explicit_line_layout_recovers_at_next_line(tmp_path, capsys):
    path = tmp_path / 'chat.json'
    path.write_text('{"text":"第一条"}\n{"text":"重复","text":"键"}\n{"text":"第三条"}\n', encoding='utf-8')
    assert any(r.fatal for r in iter_records(path))
    options = {'json_layout': 'lines'}
    source = {'source_id': 'lines', 'path': str(path), 'format': 'json', **options}
    result = _structure(tmp_path, capsys, [source], expected_exit=1)['lines']
    assert (result['read'], result['read_failures'], result['normalized']) == (3, 1, 2)
    rows = list(iter_records(path, options))
    assert [r.text for r in rows] == ['第一条', None, '第三条']
    assert rows[1].position == 2 and rows[1].error and not rows[1].fatal
    with pytest.raises(ValueError, match='records_path'):
        list(iter_records(path, {**options, 'records_path': 'nested'}))


@pytest.mark.parametrize('metadata', ['{"v":1,"v":2}', '{"v":+1}', '{"v":\u00a01}'])
def test_malformed_json_after_records_blocks_publication(tmp_path, capsys, metadata):
    raw = tmp_path / 'raw'
    raw.mkdir()
    files = {split: f'{split}.json' for split in ('train', 'val', 'test')}
    for split, filename in files.items():
        tail = metadata if split == 'train' else '{}'
        (raw / filename).write_text(
            '{"data":[{"text":"' + split + '"}],"metadata":' + tail + '}', encoding='utf-8')
    config = tmp_path / 'clean.yaml'
    config.write_text(json.dumps({'datasets': [{
        'name': 'docs', 'path': raw.name, 'split_files': files, 'records_path': 'data',
    }]}), encoding='utf-8')
    output = tmp_path / 'converted'
    assert cli.main(['convert', '--config', str(config), '--dataset-path', str(tmp_path),
                     '--output-dir', str(output)]) == 1
    assert 'train.json' in capsys.readouterr().err
    assert not (output / 'docs').exists()


def test_structure_covers_mixed_parquet_and_unmapped_rows(tmp_path, capsys):
    path = tmp_path / 'mixed.parquet'
    pq.write_table(pa.table({
        'messages': [[{'role': 'user', 'content': '私密提问'},
                      {'role': 'assistant', 'content': '私密回答'}], None, None, None],
        'question': [None, '私密提问', None, None],
        'answer': [None, '私密回答', None, None],
        'text': [None, None, '私密正文', None],
        'details': [None, None, None, {'body': '私密漏映射'}],
    }), path)
    corpus = tmp_path / 'conversation.jsonl'
    corpus.write_text('["一问","一答","追问"]\n{bad}\n["新问","新答","再问","再答"]\n', encoding='utf-8')
    result = _structure(tmp_path, capsys, [
        {'source_id': 'mixed', 'path': str(path), 'format': 'parquet', 'batch_size': 1},
        {'source_id': 'chat', 'path': str(corpus), 'format': 'jsonl', 'record_type': 'dialogue_turns',
         'audit_rules': ['dialogue_pair']},
    ], expected_exit=1)
    assert '私密' not in json.dumps(result, ensure_ascii=False)
    mixed = result['mixed']
    assert mixed['read'] == 4 and mixed['normalization_failures'] == 1
    assert mixed['fields']['$.messages'] == {'array': 1, 'null': 3}
    assert mixed['fields']['$.messages[].content'] == {'str': 2}
    assert mixed['fields']['$.details.body'] == {'str': 1}
    assert mixed['layouts'] == {'messages': 1, 'question_answer': 1, 'text': 1}
    assert mixed['by_type'] == {'single': 2, 'unknown': 1}
    assert mixed['issues']['null_text'] == 1
    chat = result['chat']
    assert chat['read'] == 3 and chat['read_failures'] == 1
    assert chat['roles'] == {'user': 4, 'assistant': 3}
    assert chat['message_counts'] == {'3': 1, '4': 1}
    assert chat['issues'] == {'missing_reply': 1}
    assert chat['rule_hits'] == {'dialogue_pair': 1}


def test_structure_bounds_dynamic_keys_and_distinguishes_literal_dots(tmp_path, capsys):
    path = tmp_path / 'dynamic.jsonl'
    raw = {'a.b': '正文', 'a': {'b': 2}, 'messages': ['原文'] * 40,
           'metadata': {f'key{i}': True for i in range(500)}}
    path.write_text(json.dumps(raw), encoding='utf-8')
    view = _structure(tmp_path, capsys, [
        {'source_id': 'demo', 'path': str(path), 'format': 'jsonl'},
    ])['demo']
    assert view['fields']['$["a.b"]'] == {'str': 1}
    assert view['fields']['$.a.b'] == {'int': 1}
    assert view['fields_truncated'] and len(view['fields']) == 128
    assert view['message_counts'] == {'33+': 1}
    assert view['roles'] == {'unknown': 40}


def test_structure_distinguishes_missing_replies_from_unassembled_messages(tmp_path, capsys):
    # The same question can appear in an alternating transcript, a list
    # without speaker labels, or separate nodes of a branching message tree.
    conversations = [
        ['哪天休息？', '周一。'], ['哪天休息？', '周一。', '几点关门？'],
        ['哪天休息？', '周一。', '几点关门？', ''],
        ['哪天休息？', '周一。', '几点关门？', ' ', '能晚点吗？'],
    ]
    path = tmp_path / 'chats.json'
    path.write_text('\n'.join(json.dumps({'conversations': [
        {'from': ['human', 'gpt'][i % 2], 'value': text} for i, text in enumerate(turns)
    ]}) for turns in conversations), encoding='utf-8')
    unlabeled = tmp_path / 'unlabeled.json'
    unlabeled.write_text(json.dumps([{'messages': [{'message': t} for t in conversations[0]]}]), encoding='utf-8')
    tree = tmp_path / 'tree.parquet'
    pq.write_table(pa.table({
        'message_id': ['q', 'a1', 'a2'], 'parent_id': [None, 'q', 'q'],
        'role': ['prompter', 'assistant', 'assistant'], 'text': ['哪天休息？', '周一。', '周一闭馆。'],
    }), tree)
    views = _structure(tmp_path, capsys, [
        {'source_id': 'chats', 'path': str(path), 'format': 'json', 'json_layout': 'lines',
         'audit_rules': ['dialogue_pair']},
        {'source_id': 'unlabeled', 'path': str(unlabeled), 'format': 'json',
         'field_mapping': {'message': 'messages.text'}},
        {'source_id': 'tree', 'path': str(tree), 'format': 'parquet', 'role_mapping': {'prompter': 'user'}},
    ])
    # Each affected record counts once even when it has both conditions.
    assert views['chats']['rule_hits'] == {'dialogue_pair': 3}
    assert views['chats']['issues'] == {'missing_reply': 3, 'empty_text': 1}
    assert views['chats']['by_type'] == {'single': 4}
    assert views['unlabeled']['roles'] == {'unknown': 2}
    assert views['unlabeled']['issues'] == {'missing_role': 1, 'unknown_boundary': 1}
    assert views['tree']['fields']['$.parent_id'] == {'str': 2, 'null': 1}
    assert views['tree']['roles'] == {'user': 1, 'assistant': 2}
    assert views['tree']['by_type'] == {'unknown': 3}
    assert views['tree']['rule_hits'] == views['unlabeled']['rule_hits'] == {}


def test_audit_then_clean_and_read_back_exact_text(tmp_path, capsys):
    # Hand-written oracle. A replacement character is flagged in both rows,
    # but only the one ABOVE the configured ratio should be rejected.
    values = [
        '  甲\r\n\t乙  ', 'Q\ufffdAB', 'Q\ufffd', '甲\x00乙', ' \t　', 'a',
        '完整', 'A' * 16, 'B' * 17, 'e\u0301文', 'é文', '\ud800', '末行🙂',
    ]
    raw = tmp_path / 'raw'
    raw.mkdir()
    source = raw / 'rows.jsonl'
    payload = ''.join(json.dumps({'doc': {'body': text}, 'prompt': '忽略', 'response': '摘要'}) + '\n'
                      for text in values)
    source.write_bytes((payload + '{bad}\n{"doc":{"body":"恢复"}}\n').encode('utf-8-sig'))
    before = source.read_bytes()
    view = _structure(tmp_path, capsys, [
        {'source_id': 'docs', 'path': str(source), 'format': 'jsonl', 'field_mapping': {'doc.body': 'text'}},
    ], expected_exit=1)['docs']
    assert view['fields']['$.doc.body'] == {'str': 14}
    assert view['rule_hits'] == {'empty_text': 1, 'unicode_integrity': 4}
    assert view['read'] == 15 and view['read_failures'] == 1

    for split in ('val', 'test'):
        (raw / f'{split}.jsonl').write_text(json.dumps({'doc': {'body': split}}), encoding='utf-8')
    config = tmp_path / 'clean.yaml'
    config.write_text(json.dumps({'datasets': [{
        'name': 'docs', 'path': raw.name, 'text_field': 'doc.body', 'duplicate_policy': 'drop',
        'split_files': {'train': source.name, 'val': 'val.jsonl', 'test': 'test.jsonl'},
        'quality_rules': {'min_chars': 2, 'max_chars': 16,
                          'max_replacement_ratio': 0.25, 'max_control_ratio': 0},
        'rows_per_shard': 3, 'row_group_size': 1,
    }]}), encoding='utf-8')
    output = tmp_path / 'converted'
    args = ['--config', str(config), '--dataset-path', str(tmp_path)]
    assert cli.main(['convert', *args, '--output-dir', str(output)]) == 0
    capsys.readouterr()
    root = output / 'docs'
    assert cli.main(['verify', '--dataset-dir', str(root)]) == 0
    kept = [row for path in sorted((root / 'train').glob('*.parquet')) for row in pq.read_table(path).to_pylist()]
    expected = {1: '  甲\r\n\t乙  ', 2: 'Q\ufffdAB', 7: '完整', 8: 'A' * 16,
                10: 'e\u0301文', 13: '末行🙂', 15: '恢复'}
    assert [(r['source_position'], r['text']) for r in kept] == list(expected.items())
    capsys.readouterr()
    assert cli.main(['inspect', '--dataset-path', str(root), '--sample-size', '3']) == 0
    preview = json.loads(capsys.readouterr().out)
    assert [s['preview'] for part in preview if part['split'] == 'train'
            for s in part['samples']] == list(expected.values())
    assert kept[0]['normalized_sha256'] == sha256('  甲\n\t乙  '.encode()).hexdigest()
    assert kept[4]['normalized_sha256'] == sha256('é文'.encode()).hexdigest()
    rejections = [json.loads(line) for line in (root / 'rejections.jsonl').read_bytes().splitlines()]
    assert len(kept) + len(rejections) == view['read']
    assert {r['source_position']: r['reason_codes'] for r in rejections} == {
        3: ['max_replacement_ratio'], 4: ['max_control_ratio'], 5: ['reader_error'],
        6: ['min_chars'], 9: ['max_chars'], 11: ['normalized_exact_duplicate'],
        12: ['reader_error'], 14: ['reader_error'],
    }
    duplicate, = [r for r in rejections if r['source_position'] == 11]
    assert duplicate['kept_sample_id'] == kept[4]['sample_id']
    assert source.read_bytes() == before
