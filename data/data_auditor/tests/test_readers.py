import csv
from contextlib import closing
from decimal import Decimal
from io import StringIO
from pathlib import Path

import pytest

from data_auditor.data_reader.loader import SourcePathConflict, iter_records
from data_auditor.data_reader.readers.json_reader import read_json


def _records(path: Path, source_format: str, **options):
    source = {'source_id': 'example', 'path': path, 'format': source_format, **options}
    return iter_records(source, base_dir=path.parent)


def test_json_streams_nested_records_and_validates_trailing_content(tmp_path):
    path = tmp_path / 'source.json'
    path.write_text(
        '{"metadata":{"note":"untouched"},"nested.key":{"rows":'
        '[{"question":" \\r\\n 中文 ","valid":true},{"question":"second","valid":null}]},'
        '"extra":false} trailing',
        encoding='utf-8',
    )

    first, second, bad = _records(path, 'json', records_path=['nested.key', 'rows'])

    assert first.raw == {'question': ' \r\n 中文 ', 'valid': True}
    assert second.raw == {'question': 'second', 'valid': None}
    assert [first.source_record, second.source_record, bad.source_record] == [1, 2, 3]
    assert all(item.source_file == str(path) and item.source_id == 'example' for item in (first, second, bad))
    assert bad.read_error == 'Invalid JSON document'


def test_json_single_object_array_layout_empty_and_missing_path(tmp_path):
    path = tmp_path / 'source.json'
    path.write_text('{"question":"Q","reply":" A ","n":123}', encoding='utf-8')
    first, = _records(path, 'json', json_layout='object')
    assert first.raw == {'question': 'Q', 'reply': ' A ', 'n': 123}
    wrong_layout, = _records(path, 'json', json_layout='array')
    assert wrong_layout.read_error == 'JSON record list must be an array'
    missing, = _records(path, 'json', records_path='absent.rows')
    assert missing.read_error == 'JSON records_path is missing'
    assert missing.source_record is None

    path.write_text('[]', encoding='utf-8')
    assert list(_records(path, 'json')) == []
    path.write_bytes(b'')
    empty, = _records(path, 'json')
    assert empty.read_error is not None
    path.write_bytes(b'{"invalid":"\xff"}')
    encoding_error, = _records(path, 'json')
    assert encoding_error.read_error == 'Invalid text encoding in JSON document'


def test_jsonl_recovers_from_bad_lines_and_reports_auto_confidence(tmp_path):
    path = tmp_path / 'source.jsonl'
    path.write_bytes(b'{"text":"  one  "}\r\n{broken}\r\n{"text":"\xff"}\n\n{"text":"last"}\r')

    records = list(_records(path, 'jsonl', encoding='auto'))

    assert [r.source_record for r in records] == [1, 2, 3, 4, 5]
    assert [r.raw for r in records] == [{'text': '  one  '}, None, None, None, {'text': 'last'}]
    assert [r.read_error for r in records] == [
        None, 'Invalid JSONL line', 'Invalid text encoding in JSONL line', 'Invalid JSONL line', None,
    ]
    assert records[0].metadata['encoding_confidence'] == 0.0
    assert records[0].metadata['encoding_detection'] == 'inconclusive'
    path.write_bytes(b'')
    assert list(_records(path, 'jsonl')) == []


@pytest.mark.parametrize('source_format', ['json', 'jsonl'])
def test_json_formats_preserve_escaped_code_points_and_reject_duplicate_fields(tmp_path, source_format):
    path = tmp_path / f'source.{source_format}'
    contents = [br'{"text":"\ud800\udfff","n":1.2345678912345678912345}', br'{"text":"first","text":"second"}', br'{"text":"last"}']
    source = b'[' + b','.join(contents) + b']' if source_format == 'json' else b'\n'.join(contents)
    path.write_bytes(source)

    first, duplicate, last = _records(path, source_format)

    assert first.raw == {'text': '\U000103ff', 'n': Decimal('1.2345678912345678912345')}
    assert duplicate.source_record == 2 and duplicate.read_error is not None
    assert last.raw == {'text': 'last'}


def test_json_stream_preserves_lone_escaped_surrogates(tmp_path):
    path = tmp_path / 'source.json'
    path.write_bytes(br'{"text":"\ud800 spaced \udfff"}')
    record, = _records(path, 'json')

    assert record.raw == {'text': '\ud800 spaced \udfff'}


def test_json_iteration_can_stop_without_reading_the_remaining_document():
    contents = '[' + ','.join(['{"text":"example"}'] * 10_000) + ']'
    stream = StringIO(contents)
    records = read_json(stream, {})

    assert next(records).raw == {'text': 'example'}
    position = stream.tell()
    records.close()

    assert position == stream.tell() < len(contents)


def test_txt_preserves_ordinals_blank_lines_and_each_newline_kind(tmp_path):
    path = tmp_path / 'source.txt'
    text = ' \t第一行 \r\n\r\n另一行\r末行\n最后 '
    path.write_bytes(text.encode('utf-8'))

    lines = list(_records(path, 'txt'))

    assert [line.source_record for line in lines] == [1, 2, 3, 4, 5]
    assert [line.raw for line in lines] == [' \t第一行 \r\n', '\r\n', '另一行\r', '末行\n', '最后 ']
    assert [item.raw for item in _records(path, 'txt', text_mode='file')] == [text]
    path.write_bytes(b'')
    assert list(_records(path, 'txt', text_mode='file')) == []


def test_txt_preserves_bom_and_separators_across_read_boundary(tmp_path):
    path = tmp_path / 'source.txt'
    first = '\ufeff' + 'x' * (64 * 1024 - 2) + '|#|'
    second = ' \r\n中文 |#|'
    third = 'third  '
    path.write_bytes((first + second + third).encode('utf-8'))

    records = list(_records(path, 'txt', text_mode='separator', separator='|#|', encoding='auto'))

    assert [record.raw for record in records] == [first, second, third]
    assert records[0].metadata['encoding_bom'] == 'utf-8'
    assert records[0].metadata['encoding_confidence'] == 1.0


def test_csv_preserves_multiline_cells_and_reports_physical_start(tmp_path):
    path = tmp_path / 'source.csv'
    path.write_bytes(b"question;answer\r\n'first\r\nquestion';' yes '\r\nshort\r\nlast;\r\n")

    records = list(_records(path, 'csv', delimiter=';', quotechar="'"))

    assert [record.source_record for record in records] == [2, 4, 5]
    assert records[0].raw == {'question': 'first\r\nquestion', 'answer': ' yes '}
    assert records[1].read_error == 'CSV row column count does not match the header'
    assert records[2].raw == {'question': 'last', 'answer': ''}
    path.write_bytes(b'')
    assert list(_records(path, 'csv')) == []


def test_csv_keeps_long_fields_and_restores_the_global_field_limit(tmp_path):
    field = "你" * 131073
    path = tmp_path / "long.csv"
    path.write_text(f'text\n"{field}"\nnext\n', encoding="utf-8")
    previous_limit = csv.field_size_limit()
    with closing(_records(path, "csv")) as records:
        first = next(records)
        assert first.raw == {"text": field}
        assert csv.field_size_limit() == previous_limit
        assert next(records).raw == {"text": "next"}


def test_csv_custom_columns_and_non_utf8_encoding(tmp_path):
    path = tmp_path / 'source.csv'
    path.write_bytes('原始问题, 好的 \n'.encode('gb18030'))
    only, = _records(path, 'csv', column_names=['question', 'answer'], encoding='gb18030')
    assert only.raw == {'question': '原始问题', 'answer': ' 好的 '}
    assert only.source_record == 1

    path.write_bytes(b'question,answer\ninvalid,\xff\nvalid,ok\n')
    damaged, valid = _records(path, 'csv')
    assert damaged.read_error == 'Invalid text encoding in CSV row'
    assert valid.raw == {'question': 'valid', 'answer': 'ok'}


def test_parquet_projects_columns_preserves_types_and_uses_configured_batches(tmp_path, monkeypatch):
    import pyarrow as pa
    from pyarrow import parquet as pq

    path = tmp_path / 'source.parquet'
    size = 4097
    pq.write_table(pa.table({
        'text': [' 保真 '] * (size - 1) + [None],
        'number': list(range(size)),
        'unused': [True] * size,
    }), path)
    calls = []
    original = pq.ParquetFile.iter_batches

    def observe_batches(self, *args, **kwargs):
        for batch in original(self, *args, **kwargs):
            calls.append(batch.num_rows)
            yield batch

    monkeypatch.setattr(pq.ParquetFile, 'iter_batches', observe_batches)
    records = list(_records(path, 'parquet', columns=['text', 'number'], batch_size=1024))

    assert calls == [1024, 1024, 1024, 1024, 1]
    assert len(records) == size
    assert records[0].raw == {'text': ' 保真 ', 'number': 0}
    assert records[-1].raw == {'text': None, 'number': size - 1}
    assert records[-1].source_record == size

    path.write_bytes(b'')
    damaged, = _records(path, 'parquet')
    assert damaged.read_error == 'Could not read Parquet metadata or data'
    pq.write_table(pa.table({'text': pa.array([], type=pa.string())}), path)
    assert list(_records(path, 'parquet')) == []


def test_directory_resolves_from_project_and_reports_invalid_paths(tmp_path):
    directory = tmp_path / 'inputs'
    directory.mkdir()
    (directory / 'b.txt').write_bytes(b'b')
    (directory / 'a.TXT').write_bytes(b'a')
    (directory / 'ignore.csv').write_bytes(b'ignored')
    nested = directory / 'nested'
    nested.mkdir()
    (nested / 'c.txt').write_bytes(b'c')
    source = {'source_id': 'text', 'path': 'inputs', 'format': 'txt'}

    assert [record.raw for record in iter_records(source, base_dir=tmp_path)] == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='File extension does not match'):
        list(_records(directory / 'ignore.csv', 'txt'))
    with pytest.raises(FileNotFoundError, match='does not exist'):
        list(_records(directory / 'missing.txt', 'txt'))
    with pytest.raises(FileNotFoundError, match='No .parquet files found'):
        list(_records(directory, 'parquet'))


def test_reports_empty_file_encoding_and_rejects_protected_symlink(tmp_path):
    directory = tmp_path / 'inputs'
    directory.mkdir()
    (directory / 'empty.jsonl').write_bytes(b'')
    protected = tmp_path / 'findings.jsonl'
    protected.write_bytes(b'{"text":"output"}')
    (directory / 'raw.jsonl').symlink_to(protected)
    source = {'source_id': 'example', 'path': directory, 'format': 'jsonl', 'encoding': 'auto'}
    files = []

    with pytest.raises(SourcePathConflict, match='Source file is an audit output'):
        list(iter_records(source, base_dir=tmp_path, protected_paths=[protected], on_file=lambda path, info: files.append((path, info))))

    assert [(path.name, info['encoding_confidence']) for path, info in files] == [('empty.jsonl', 0.5)]
