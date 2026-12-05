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
from tasks.local_sft import LocalSFT
from tasks.sft.sft_audit import ordered_records_fingerprint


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


def test_txt_document_limit_requires_an_explicit_boundary_choice(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("first document", encoding="utf-8")
    reader_options = {"text_field": "text", "txt_document_max_bytes": 6}
    with pytest.raises(ValueError, match="use --txt-mode chunk"):
        list(prepare_pretrain_data.iter_documents(source, txt_mode="document", **reader_options))
    chunks = prepare_pretrain_data.iter_documents(
        source, txt_mode="chunk", txt_chunk_chars=6, **reader_options,
    )
    assert "".join(text for _, text in chunks) == "first document"
    assert list(prepare_pretrain_data.iter_documents(
        source, text_field="text", txt_mode="document", txt_document_max_bytes=14,
    )) == [(str(source), "first document")]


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


@pytest.mark.parametrize("ratio, destination", [("0.000001", "val"), ("0.999999", "train")])
def test_empty_automatic_split_moves_duplicate_group(tmp_path, ratio, destination):
    source = tmp_path / "input.txt"
    source.write_text("first\nsecond\nfirst\n", encoding="utf-8")
    output = tmp_path / "prepared"
    assert prepare_pretrain_data.main([
        "--train-input", str(source), "--output-dir", str(output),
        "--txt-mode", "line", "--val-ratio", ratio, "--no-deduplicate",
    ]) == 0
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["split"]["empty_split_fallback"]["destination"] == destination
    assert manifest["split"]["actual_validation_ratio"] == (2 if destination == "val" else 1) / 3
    rows = {"train": [], "val": []}
    for shard in manifest["shards"]:
        rows[shard["split"]].extend(
            pq.read_table(output / shard["filename"]).column("text").to_pylist()
        )
    assert rows[destination] == ["first", "first"]
    assert rows["train" if destination == "val" else "val"] == ["second"]


def test_automatic_split_requires_distinct_documents(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("same\nsame\n", encoding="utf-8")
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="two distinct clean documents.*--val-input"):
        prepare_pretrain_data.main([
            "--train-input", str(source), "--output-dir", str(output), "--txt-mode", "line",
        ])
    assert not output.exists()


@pytest.mark.parametrize(
    "ratio, has_fallback, validation_group",
    [("0.000001", True, "book-a"), ("0.5", False, "book-b")],
)
def test_grouped_automatic_split_keeps_cross_file_chunks_together(
    tmp_path, ratio, has_fallback, validation_group,
):
    sources = [tmp_path / name for name in ("a.jsonl", "b.jsonl")]
    for index, source in enumerate(sources):
        source.write_text("".join(
            json.dumps({"text": f"{group} chunk {index}", "source": {"book": group}}) + "\n"
            for group in ("book-a", "book-b")
        ), encoding="utf-8")
    output = tmp_path / "prepared"
    assert prepare_pretrain_data.main([
        "--train-input", str(sources[0]), "--train-input", str(sources[1]),
        "--output-dir", str(output), "--source-group-field", "source.book",
        "--val-ratio", ratio, "--split-seed", "1",
    ]) == 0
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["split"]["source_group_field"] == "source.book"
    fallback = manifest["split"].get("empty_split_fallback")
    assert (fallback is not None) == has_fallback
    if fallback is not None:
        assert fallback["method"] == "first_source_group"
    rows = {
        shard["split"]: pq.read_table(output / shard["filename"]).column("text").to_pylist()
        for shard in manifest["shards"]
    }
    training_group, = {"book-a", "book-b"} - {validation_group}
    assert rows == {
        "train": [f"{training_group} chunk {index}" for index in range(2)],
        "val": [f"{validation_group} chunk {index}" for index in range(2)],
    }


@pytest.mark.parametrize(
    "groups, texts, error",
    [
        (["one", "one"], ["first", "second"], "two distinct source groups.*--val-input"),
        (["one", ""], ["first", "second"], "source group field.*empty"),
        (["one", "two"], ["same", "same"], "identical text is assigned to both splits"),
    ],
)
def test_grouped_split_rejects_invalid_or_leaking_groups(tmp_path, groups, texts, error):
    source = tmp_path / "input.jsonl"
    source.write_text("".join(
        json.dumps({"text": text, "group": group}) + "\n" for group, text in zip(groups, texts)
    ), encoding="utf-8")
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match=error):
        prepare_pretrain_data.main([
            "--train-input", str(source), "--output-dir", str(output),
            "--source-group-field", "group", "--no-deduplicate", "--val-ratio", "0.000001",
        ])
    assert not output.exists()


def test_nonempty_automatic_split_keeps_hash_assignment(tmp_path):
    source = tmp_path / "input.txt"
    texts = [f"document {index}" for index in range(20)]
    source.write_text("\n".join(texts), encoding="utf-8")
    output = tmp_path / "prepared"
    assert prepare_pretrain_data.main([
        "--train-input", str(source), "--output-dir", str(output),
        "--txt-mode", "line", "--val-ratio", "0.5", "--split-seed", "0",
    ]) == 0
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert "empty_split_fallback" not in manifest["split"]
    expected_val = [
        text for text in texts if prepare_pretrain_data._stable_validation_split(
            hashlib.sha256(text.encode()).digest(), ratio=0.5, seed=0,
        )
    ]
    validation = next(shard for shard in manifest["shards"] if shard["split"] == "val")
    assert pq.read_table(output / validation["filename"]).column("text").to_pylist() == expected_val


def test_dialogue_csv_to_stage_records(tmp_path):
    messages = [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "答案"}]
    source = tmp_path / "dialogue.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["messages"], [json.dumps(messages)]])
    assert next(prepare_base_dialogue.iter_records(source))[2] == {"messages": messages}
    output = tmp_path / "sft.parquet"
    prepare_sft_parquet.main(["--input", str(source), "--output", str(output)])
    assert next(iter_records(output, stage="sft", source=output))[1] == {"messages": messages}


def test_sft_fingerprint_matches_across_nested_json_csv_and_parquet(tmp_path):
    messages = [
        {"role": "user", "content": "计算\n1 + 2"},
        {"role": "assistant", "content": "3", "reasoning_content": "  1 + 2 = 3"},
    ]
    options = {"truncation": "error"}
    wrapped = tmp_path / "source.json"
    row = {"messages": messages, "sft_options": options}
    wrapped.write_text(json.dumps({"data": [row]}), encoding="utf-8")
    direct = tmp_path / "direct.json"
    direct.write_text(json.dumps(dict(row, data=[])), encoding="utf-8")
    csv_path = tmp_path / "source.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([
            ["messages", "sft_options"],
            [json.dumps(messages), json.dumps(options)],
        ])
    expected = LocalSFT(wrapped).rows
    for source in (wrapped, direct, csv_path):
        output = source.with_suffix(f"{source.suffix}.parquet")
        prepare_sft_parquet.main(["--input", str(source), "--output", str(output)])
        actual = LocalSFT(output).rows
        assert actual == expected
        assert ordered_records_fingerprint(actual) == ordered_records_fingerprint(expected)


@pytest.mark.parametrize(("converter", "row"), [
    (prepare_sft_parquet, {"messages": [
        {"role": "user", "content": "问题"}, {"role": "assistant", "content": "答案"},
    ]}),
    (prepare_rl_parquet, {"id": "math-1", "domain": "math", "prompt": "1 + 2 = ?",
                          "verifier": {"type": "math_answer", "expected": "3"}}),
])
def test_ambiguous_json_wrappers_fail_before_publishing(tmp_path, converter, row):
    source = tmp_path / "ambiguous.json"
    source.write_text(json.dumps({"data": [], "train": [row]}), encoding="utf-8")
    output = tmp_path / "output.parquet"
    with pytest.raises(ValueError, match=r"ambiguous\.json: ambiguous JSON dataset wrappers"):
        converter.main(["--input", str(source), "--output", str(output)])
    assert not output.exists()


def test_rl_csv_to_versioned_parquet(tmp_path):
    source = tmp_path / "tasks.csv"
    verifier = {"type": "math_answer", "expected": "3"}
    process_checks = [{"target": "answer", "verifier": verifier}]
    with source.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([
            ["id", "domain", "prompt", "verifier", "process_checks"],
            ["math-1", "math", "1 + 2 = ?", json.dumps(verifier), json.dumps(process_checks)],
        ])
    output = tmp_path / "rl.parquet"
    prepare_rl_parquet.main(["--input", str(source), "--output", str(output)])
    row = next(iter_records(output, stage="rl", source=output))[1]
    assert row["verifier"] == verifier
    assert row["process_checks"] == process_checks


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


@pytest.mark.parametrize("trusted_digest", [True, False])
def test_full_download_replaces_same_size_file_and_records_digest(tmp_path, monkeypatch, trusted_digest):
    old = b"old dataset\n"
    new = b"new dataset\n"
    digest = hashlib.sha256(new).hexdigest()
    source = {"kind": "ms", "id": "example/dataset"}
    remote = {"Path": "dataset.txt", "Size": len(new), "Type": "blob"}
    if trusted_digest:
        remote["Sha256"] = digest
    target = tmp_path / "dataset.txt"
    target.write_bytes(old)
    calls = []

    def open_url(url, headers, timeout):
        if "/repo/tree?" in url:
            listing = {"Code": 200, "Data": {"Files": [remote], "TotalCount": 1}}
            return io.BytesIO(json.dumps(listing).encode())
        calls.append(url)
        response = io.BytesIO(new)
        response.status = 200
        response.headers = Message()
        response.headers["Content-Length"] = str(len(new))
        return response

    monkeypatch.setattr(downloader.hub, "_open_url", open_url)
    assert downloader.download_full(source, tmp_path, 1, None, 1) == 0
    assert target.read_bytes() == new
    manifest = json.loads((tmp_path / downloader.FULL_MANIFEST).read_text())
    assert manifest["files"] == [{
        "path": target.name,
        "size": len(new),
        "sha256": digest,
        "expected_sha256": digest if trusted_digest else None,
        "git_blob_sha1": None,
        "upstream_verified": trusted_digest,
    }]
    assert downloader.download_full(source, tmp_path, 1, None, 1) == 0
    assert len(calls) == (1 if trusted_digest else 2)

    if trusted_digest:
        remote["Sha256"] = hashlib.sha256(old).hexdigest()
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            downloader.download_full(source, tmp_path, 1, None, 1)
        assert target.read_bytes() == new
        assert not (tmp_path / downloader.FULL_MANIFEST).exists()
        assert list(tmp_path.iterdir()) == [target]


def test_github_full_download_pins_commit_and_checks_blob(tmp_path, monkeypatch):
    payload = b"dataset rows\n"
    revision = "a" * 40
    blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False).hexdigest()
    calls = []

    def open_url(url, headers, timeout):
        calls.append(url)
        if url.endswith("/commits/HEAD"):
            body = json.dumps({"sha": revision}).encode()
        elif url.endswith(f"/git/trees/{revision}?recursive=1"):
            body = json.dumps({"tree": [{
                "path": "dataset.txt", "size": len(payload), "type": "blob", "sha": blob,
            }]}).encode()
        else:
            assert url == f"https://raw.githubusercontent.com/example/dataset/{revision}/dataset.txt"
            body = payload
        response = io.BytesIO(body)
        response.status = 200
        response.headers = Message()
        response.headers["Content-Length"] = str(len(body))
        return response

    monkeypatch.setattr(downloader.hub, "_open_url", open_url)
    source = {"kind": "gh", "id": "example/dataset"}
    assert downloader.download_full(source, tmp_path, 1, None, 1) == 0
    assert len(calls) == 3
    manifest = json.loads((tmp_path / downloader.FULL_MANIFEST).read_text())
    assert manifest["revision"] == revision
    assert manifest["files"][0]["git_blob_sha1"] == blob
    assert manifest["files"][0]["upstream_verified"]
