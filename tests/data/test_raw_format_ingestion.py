import csv
import gzip
import hashlib
import io
import json
from email.message import Message

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.acquisition import download_workbook_datasets as downloader
from data.base import prepare_base_dialogue, prepare_pretrain_data
from data.parquet_records import iter_records
from data.raw_records import iter_structured_rows
from data.rl import prepare_rl_parquet
from data.sft import prepare_sft_parquet


@pytest.mark.parametrize("suffix", [".csv", ".parquet", ".jsonl.gz", ".json"])
def test_pretrain_ingests_raw_formats_and_records_source_hash(tmp_path, suffix):
    source = tmp_path / f"train{suffix}"
    text = '中文正文\nEnglish, "quoted"'
    if suffix == ".csv":
        with source.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows([["body"], [text]])
    elif suffix == ".parquet":
        pq.write_table(pa.table({"body": [text]}), source)
    elif suffix == ".jsonl.gz":
        source.write_bytes(gzip.compress(json.dumps({"body": text}).encode() + b"\n"))
    else:
        source.write_text(json.dumps({"data": [{"body": text}], "meta": 1}), encoding="utf-8")
    val = tmp_path / "validation.txt"
    val.write_text("validation document", encoding="utf-8")
    output = tmp_path / "prepared"
    assert prepare_pretrain_data.main([
        "--train-input", str(source), "--val-input", str(val),
        "--output-dir", str(output), "--text-field", "body",
    ]) == 0
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["source_files"][0]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert pq.read_table(output / manifest["shards"][0]["filename"]).column("text").to_pylist() == [text]


def test_json_array_streams_and_rejects_duplicate_keys(tmp_path):
    source = tmp_path / "records.json"
    first = {"text": ("a" * 65520) + '\\\"世界, []'}
    source.write_text(
        "[" + json.dumps(first, ensure_ascii=False) + ',{"text":"a","text":"b"}]',
        encoding="utf-8",
    )
    rows = iter_structured_rows(source)
    assert next(rows) == (f"{source}:1", first)
    with pytest.raises(ValueError, match="duplicate"):
        next(rows)


def test_txt_chunk_manifest_and_paragraph_boundaries(tmp_path):
    source = tmp_path / "train.txt"
    source.write_bytes("第一段\r\n换行\r\n \r\n第二段".encode())
    assert [row for _, row in prepare_pretrain_data.iter_documents(
        source, text_field="text", txt_mode="paragraph",
    )] == ["第一段\n换行", "第二段"]
    val = tmp_path / "validation.jsonl"
    val.write_text('{"text":"validation"}', encoding="utf-8")
    output = tmp_path / "prepared"
    assert prepare_pretrain_data.main([
        "--train-input", str(source), "--val-input", str(val), "--output-dir", str(output),
        "--txt-mode", "chunk", "--txt-chunk-chars", "4",
    ]) == 0
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["txt_chunk_chars"] == 4
    assert manifest["train_documents"] == 3


def test_dialogue_csv_to_stage_records(tmp_path):
    messages = [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "答案"}]
    source = tmp_path / "dialogue.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["messages"], [json.dumps(messages)]])
    assert next(prepare_base_dialogue.iter_records(source))[2] == {"messages": messages}
    output = tmp_path / "sft.parquet"
    prepare_sft_parquet.main(["--input", str(source), "--output", str(output)])
    assert next(iter_records(output, stage="sft", source=output))[1] == {"messages": messages}


def test_rl_csv_to_versioned_parquet(tmp_path):
    source = tmp_path / "tasks.csv"
    verifier = {"type": "math_answer", "expected": "3"}
    with source.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([
            ["id", "domain", "prompt", "verifier"],
            ["math-1", "math", "1 + 2 = ?", json.dumps(verifier)],
        ])
    output = tmp_path / "rl.parquet"
    prepare_rl_parquet.main(["--input", str(source), "--output", str(output)])
    assert next(iter_records(output, stage="rl", source=output))[1]["verifier"] == verifier


@pytest.mark.parametrize("resume", [True, False])
def test_http_download_resumes_or_restarts(tmp_path, monkeypatch, resume):
    payload = b"dataset rows\n"
    target = tmp_path / "dataset.txt"
    calls = []

    class Response(io.BytesIO):
        def __init__(self, body, status, **headers):
            super().__init__(body)
            self.status = status
            self.headers = Message()
            for key, value in headers.items():
                self.headers[key.replace("_", "-")] = value

    def open_url(url, headers, timeout):
        calls.append(headers)
        if len(calls) == 1:
            return Response(payload[:5], 200, ETag='"v1"', Content_Length=str(len(payload)))
        if resume:
            return Response(
                payload[5:], 206, ETag='"v1"',
                Content_Range=f"bytes 5-{len(payload) - 1}/{len(payload)}",
            )
        return Response(payload, 200, ETag='"v2"', Content_Length=str(len(payload)))

    monkeypatch.setattr(downloader.hub, "_open_url", open_url)
    with pytest.raises(ValueError, match="size mismatch"):
        downloader.download_http_file("https://example.test/data", target, 1)
    assert not target.exists()
    downloader.download_http_file("https://example.test/data", target, 1)
    assert calls[1]["Range"] == "bytes=5-"
    assert calls[1]["If-Range"] == '"v1"'
    assert target.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [target]
