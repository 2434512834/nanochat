"""Round-trip identical synthetic strings across file formats and shard boundaries."""

import csv
import json
import re
import unicodedata
from hashlib import sha256
from itertools import product

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.data_auditor.data_reader.loader import iter_records
from data.data_auditor.data_reader.normalizer import normalize_record
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import verify_manifest

FRAGMENTS = (
    '  左右保留空格　', '他说："好，明天见"', '👩🏽‍💻\u200b🚀', 'Cafe\u0301、𠮷',
    'a,b\tc;d|e', '列名,"双引号"', 'مرحبا\u200cبكم', '\ufeff字面量\\n和反斜杠\\',
)
SEPARATORS = ('\n', '\r', '\r\n', '\n\n', '\t', '\u2028', '\u2029', '\u00a0')


def _write(path, bodies):
    rows = [{'prompt': '无关列', 'body': body} for body in bodies]
    positions = range(1, len(rows) + 1)
    if path.suffix in ('.csv', '.tsv'):
        positions = []
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['prompt', 'body'],
                                    delimiter=',' if path.suffix == '.csv' else '\t')
            writer.writeheader()
            line = 2
            for row in rows:
                positions.append(line)
                writer.writerow(row)
                line += 1 + len(re.findall(r'\r\n?|\n', row['body']))
    elif path.suffix == '.parquet':
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)
    elif path.suffix == '.json':
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8-sig')
    else:
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        path.write_bytes('\r\n'.join(lines).encode('utf-8-sig'))
    return dict(zip(positions, bodies, strict=True))


@pytest.mark.parametrize('fmt', ['json', 'jsonl', 'ndjson', 'csv', 'tsv', 'parquet'])
def test_same_text_and_physical_locations_across_formats(tmp_path, fmt):
    raw = tmp_path / 'raw'
    raw.mkdir()
    texts = [f'{part}{sep}中间{sep}{part}' for part, sep in product(FRAGMENTS, SEPARATORS)]
    data = {'train': texts, 'val': ['保留验证行'], 'test': ['保留测试行']}
    files = {split: f'{split}.{fmt}' for split in data}
    expected = {split: _write(raw / files[split], bodies) for split, bodies in data.items()}
    source = {'source_id': 'formats', 'format': fmt, 'path': raw, 'text_field': 'body', 'batch_size': 2}
    audited = {}
    for record in iter_records(source, base_dir=tmp_path):
        result = normalize_record(record, source)
        assert result.success, result.errors
        message, = result.sample.messages
        key = record.source_file, record.source_record
        assert key not in audited
        audited[key] = message.text
    assert audited == {(str(raw / files[s]), i): body for s, rows in expected.items() for i, body in rows.items()}

    config = {'datasets': [{'name': 'formats', 'path': 'raw', 'text_field': 'body', 'split_files': files,
                            'rows_per_shard': 7, 'row_group_size': 3, 'duplicate_policy': 'audit',
                            'quality_rules': {'max_control_ratio': 0, 'max_replacement_ratio': 0}}]}
    out = tmp_path / 'converted'
    manifest, = convert_datasets(config, tmp_path, out)
    assert manifest['rows_read'] == 66 and manifest['rows_skipped'] == 0
    assert verify_manifest(out / 'formats', reject_cross_split=True, require_split_identities=False)['status'] == 'ok'
    for split, rows in expected.items():
        for shard in sorted((out / 'formats' / split).glob('*.parquet')):
            for row in pq.read_table(shard).to_pylist():
                body = rows.pop(row['source_position'])
                assert row['source_file'] == files[split]
                assert row['text'].encode('utf-8') == body.encode('utf-8')
                canonical = unicodedata.normalize('NFC', re.sub(r'\r\n?', '\n', body))
                assert row['normalized_sha256'] == sha256(canonical.encode('utf-8')).hexdigest()
        assert not rows
