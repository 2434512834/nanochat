"""Exercise local dataset readers with temporary source files."""

import json

import pytest

from data.dataset_reader import detect_format, iter_records


@pytest.mark.parametrize(("extension", "delimiter"), [("csv", ","), ("tsv", "\t")])
def test_delimited_tables_preserve_extra_fields_and_recover(extension, delimiter, tmp_path):
    source = tmp_path / f"corpus.{extension.upper()}"
    source.write_text(
        f"问题{delimiter}回答{delimiter}编号\n你好{delimiter}你好啊{delimiter}1\n损坏记录\n再见{delimiter}再见吧{delimiter}2\n",
        encoding="utf-8-sig",
    )
    rows = list(iter_records(source, {"text_columns": ["问题", "回答"]}))
    assert detect_format(source) == extension
    assert [(row.position, row.text) for row in rows] == [(2, "你好\n你好啊"), (3, None), (4, "再见\n再见吧")]
    assert rows[0].raw == {"问题": "你好", "回答": "你好啊", "编号": "1"}
    assert rows[1].error and not rows[1].fatal


def test_json_record_path_and_dialogues(tmp_path):
    source = tmp_path / "dialogs.json"
    source.write_text(json.dumps({"payload": {"rows": [["你好", "世界"], []]}}), encoding="utf-8")

    rows = list(iter_records(source, {"records_path": "payload.rows", "record_type": "dialogue_turns"}))
    assert rows[0].raw == ["你好", "世界"]
    assert rows[0].text == "你好\n世界"
    assert rows[1].position == 2 and rows[1].error and not rows[1].fatal

    source.write_text('{"text": " single document ", "value": 2}', encoding="utf-8")
    row, = iter_records(source)
    assert row.text == " single document " and row.raw == {"text": " single document ", "value": 2}


def test_truncated_json_reports_fatal_error_after_valid_rows(tmp_path):
    source = tmp_path / "truncated.json"
    source.write_text('[{"text": "ready"}, ', encoding="utf-8")
    first, failure = iter_records(source)
    assert first.text == "ready"
    assert failure.position == 2 and failure.fatal


@pytest.mark.parametrize("extension", ["jsonl", "ndjson"])
def test_line_delimited_json_continues_after_bad_record(extension, tmp_path):
    source = tmp_path / f"data.{extension}"
    source.write_text('{"body":{"message":"first"}}\n{invalid}\n{"body":{"message":"last"}}\n', encoding="utf-8")
    rows = list(iter_records(source, {"text_field": "body.message"}))
    assert [(row.position, row.text) for row in rows] == [(1, "first"), (2, None), (3, "last")]
    assert rows[1].error and not rows[1].fatal


def test_txt_keeps_raw_line_endings_and_supports_other_encodings(tmp_path):
    source = tmp_path / "data.txt"
    source.write_bytes(" 第一行\r\n第二行\r\n".encode("gb18030"))
    assert [row.text for row in iter_records(source, {"encoding": "gb18030"})] == [" 第一行", "第二行"]
    record, = iter_records(source, {"encoding": "gb18030", "text_mode": "file"})
    assert record.raw == record.text == " 第一行\r\n第二行\r\n"

    source.write_bytes("一次\n两次\n".encode("utf-16"))
    assert [row.text for row in iter_records(source, {"encoding": "auto"})] == ["一次", "两次"]


def test_parquet_reads_multiple_batches(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "table.parquet"
    pq.write_table(pa.table({"body": ["first", "second"], "id": [1, 2]}), source)
    rows = list(iter_records(source, {"text_field": "body", "batch_size": 1}))
    assert [(row.position, row.text, row.raw["id"]) for row in rows] == [(1, "first", 1), (2, "second", 2)]


def test_xlsx_selects_sheet_and_preserves_cell_values(tmp_path):
    from openpyxl import Workbook

    source = tmp_path / "faq.xlsx"
    workbook = Workbook()
    workbook.active.append(["unused"])
    selected = workbook.create_sheet("问答")
    selected.append(["问题", "答案", "ID"])
    selected.append(["什么时候？", "今天", 7])
    workbook.save(source)

    for selector in ("问答", 1):
        row, = iter_records(source, {"sheet": selector, "text_columns": ["问题", "答案"]})
        assert row.position == 2 and row.text == "什么时候？\n今天"
        assert row.raw["ID"] == 7

    failure, = iter_records(source, {"sheet": "缺失"})
    assert failure.fatal and failure.position is None


def test_xls_reads_legacy_workbook_and_keeps_blank_fields(tmp_path):
    xlwt = pytest.importorskip("xlwt")

    source = tmp_path / "legacy.xls"
    workbook = xlwt.Workbook()
    workbook.add_sheet("旧数据")
    sheet = workbook.add_sheet("问答")
    for index, header in enumerate(("问题", "回答", "编号")):
        sheet.write(0, index, header)
    sheet.write(1, 0, "你好")
    sheet.write(1, 2, 42)
    workbook.save(str(source))

    row, = iter_records(source, {"sheet": "问答", "text_columns": ["问题", "回答"]})
    assert row.position == 2 and row.text == "你好"
    assert row.raw == {"问题": "你好", "回答": None, "编号": 42}
