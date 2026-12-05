import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from urllib.error import HTTPError
from urllib.request import Request
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from data.acquisition import download_hf_dataset_full as downloader
from data.acquisition import download_workbook_datasets as workbook
from data.base import clean_pretrain_jsonl as cleaner
from data.base.prepare_pretrain_data import iter_documents
from data.rl.prepare_rl_parquet import main as convert_rl
from data.sft.prepare_dialogue_sft import adapt_record, prepare
from data.sft.prepare_sft_parquet import main as convert_sft
from data.sft.records import validation_manifest_path
from tasks.local_sft import LocalSFT
from tasks.multidomain import MultiDomainTask
from tasks.sft.sft_audit import build_audit_report_from_sources


def test_multiturn_preparation_preserves_history_and_groups(tmp_path):
    first = [
        {"role": "user", "content": "记住苹果"},
        {"role": "assistant", "content": "记住了。"},
        {"role": "user", "content": "我刚才说了什么？"},
        {"role": "assistant", "content": "    苹果", "reasoning_content": "参考前文。"},
    ]
    related = [*first[:2], {"role": "user", "content": "请再说一遍"}, first[-1]]
    other = [
        {"from": "human", "value": "记住梨子"},
        {"from": "gpt", "value": "记住了。"},
        {"from": "human", "value": "是什么水果？"},
        {"from": "gpt", "value": "梨子"},
    ]
    rows = [{"messages": first},
            {"messages": related + [{"role": "user", "content": "还有什么？"}]},
            {"conversations": other},
            {"messages": first}, {"messages": first[:2]},
            {"messages": first[:-1] + [{"role": "assistant", "content": "繁體中文"}]},
            {"messages": first[:-1] + [{"role": "assistant", "content": "你好，hello"}]},
            {"messages": first[:-1] + [{"role": "assistant", "content": "你好",
                                        "reasoning_content": "こんにちは"}]},
            {"messages": first[:-1] + [{"role": "assistant", "content": "１２３"}]}]
    source = tmp_path / "raw.jsonl"
    source.write_bytes(
        ("\n".join(map(json.dumps, rows[:2] + rows[3:])) + "\n").encode() + b'{"text":"\xff"}\n'
    )
    output = tmp_path / "prepared"
    val = tmp_path / "validation.jsonl"
    val.write_text(json.dumps(rows[2]), encoding="utf-8")
    report = prepare([source], output, val_inputs=[val], language_policy="strict-zh")
    splits = [list(LocalSFT(output / f"{name}.jsonl").rows) for name in ("train", "val")]
    assert report["counts"] == {
        "input": 10, "duplicate": 1, "invalid_json": 1,
        "traditional_chinese": 1, "non_chinese_letter": 2, "no_han_text": 1,
        "train": len(splits[0]), "val": len(splits[1]), "trimmed_unanswered_user": 1,
        "excel_turns": 14, "excel_truncated_turns": 0,
    }
    assert [row["messages"] for row in splits[0]] == [first, related, first[:2]]
    assert not list(output.glob("*.parquet"))
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(output / "dialogue_review.xlsx") as workbook:
        for number, name in enumerate(("train", "val"), 1):
            rows = [json.loads(line) for line in (
                output / f"{name}.jsonl"
            ).read_text(encoding="utf-8").splitlines()]
            sheet = ElementTree.fromstring(workbook.read(f"xl/worksheets/sheet{number}.xml"))
            turns = sheet.findall("x:sheetData/x:row", namespace)[1:]
            assert len(turns) == sum(len(record["messages"]) for record in rows)
            assert sheet.find("x:autoFilter", namespace) is not None
            assert turns[0].find("x:c/x:is/x:t", namespace).text == rows[0]["dialogue_id"]
    parquet = output / "train.parquet"
    convert_sft(["--input", str(output / "train.jsonl"), "--output", str(parquet)])
    assert LocalSFT(parquet).rows == splits[0]
    validation = output / "val.jsonl"
    manifest = json.loads(validation_manifest_path(validation).read_text(encoding="utf-8"))
    audit = build_audit_report_from_sources(
        [(output / "train.jsonl", "auto")], [(validation, "auto")],
    )
    assert audit["validation_file_manifests"] == [manifest]
    assert manifest["files"][0]["sha256"] == hashlib.sha256(validation.read_bytes()).hexdigest()
    with validation.open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="validation SHA-256 manifest differs"):
        build_audit_report_from_sources(
            [(output / "train.jsonl", "auto")], [(validation, "auto")],
        )


def test_local_sft_reads_disk_backed_shards_from_prefetch_thread(tmp_path):
    for index in range(3):
        (tmp_path / f"part-{index}.jsonl").write_text(
            json.dumps({"prompt": f"Question {index}", "completion": f"Answer {index}"}) + "\n",
            encoding="utf-8",
        )
    task = LocalSFT(tmp_path)
    assert len(task) == 3
    with ThreadPoolExecutor(max_workers=1) as worker:
        picked = list(worker.map(task.__getitem__, [2, 0, 1, 2]))
    assert [row["messages"][0]["content"] for row in picked] == [
        "Question 2", "Question 0", "Question 1", "Question 2",
    ]


def test_mixed_sft_keeps_code_and_formulas_across_dialogue_turns(tmp_path):
    rows = [
        {"messages": [
            {"role": "user", "content": "\u8bf7\u7528 Python \u8ba1\u7b97 x + y"},
            {"role": "assistant", "content": "```python\nx + y\n```",
             "reasoning_content": "x = 2; y = 3"},
            {"role": "user", "content": "What is the result?"},
            {"role": "assistant", "content": "\u7ed3\u679c\u662f 5\u3002"},
        ]},
        {"messages": [
            {"role": "user", "content": "\u4ec0\u4e48\u662f CUDA\uff1f"},
            {"role": "assistant", "content": "CUDA \u662f\u8ba1\u7b97\u5e73\u53f0\u3002"},
            {"role": "user", "content": "\u8c01\u5f00\u53d1\u7684\uff1f"},
            {"role": "assistant", "content": "NVIDIA"},
        ]},
    ]
    source = tmp_path / "mixed.jsonl"
    source.write_text(json.dumps(rows[0]), encoding="utf-8")
    val = tmp_path / "validation.jsonl"
    val.write_text(json.dumps(rows[1]), encoding="utf-8")
    output = tmp_path / "prepared"
    report = prepare([source], output, val_inputs=[val])
    assert report["language_policy"] == "simplified_chinese_mixed_english_v1"
    published = [row for split in ("train", "val") for row in LocalSFT(output / f"{split}.jsonl").rows]
    assert sorted(row["messages"][1]["content"] for row in published) == sorted(
        row["messages"][1]["content"] for row in rows
    )
    with_reasoning = next(row for row in published if "reasoning_content" in row["messages"][1])
    assert with_reasoning["messages"][1]["reasoning_content"] == "x = 2; y = 3"


def test_dialogue_source_adapters():
    expected = {"messages": [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": "Follow-up"},
        {"role": "assistant", "content": "Final answer"},
    ]}
    raw = ["Question", "Answer", "Follow-up", "Final answer"]
    assert adapt_record(raw, "lccc") == expected
    assert adapt_record(raw, "auto") == expected
    assert adapt_record(expected, "auto") is expected
    assert adapt_record({
        "instruction": "Human: Question\r\nAssistant: Answer\r\nHuman: Follow-up\r\nAssistant: Final",
        "input": "", "output": " answer",
    }, "belle-multiturn") == expected


def test_sft_auto_lccc_publishes_clean_rows_and_quarantines_pii(tmp_path):
    source = tmp_path / "lccc.jsonl"
    clean = ["今天去哪？", "去公园。", "带什么？", "带雨伞。"]
    other = ["想喝什么？", "喝茶。", "要热的吗？", "要温的。"]
    flagged = ["如何联系？", "请发邮件到 test@example.com。", "收到吗？", "已经收到。"]
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (clean, flagged)),
        encoding="utf-8",
    )
    output = tmp_path / "prepared"
    val = tmp_path / "validation.jsonl"
    val.write_text(json.dumps(other), encoding="utf-8")
    report = prepare([source], output, val_inputs=[val])
    assert report["counts"]["personal_information"] == 1
    assert report["counts"]["train"] == 1
    assert "test@example.com" not in (output / "rejected.jsonl").read_text(encoding="utf-8")
    rows = [row for split in ("train", "val") for row in LocalSFT(output / f"{split}.jsonl").rows]
    assert {tuple(m["content"] for m in row["messages"]) for row in rows} == {tuple(clean), tuple(other)}


@pytest.mark.parametrize("tail,truncated", [(b"", False), (b'{"text":"longer"}\n', True)])
def test_pretrain_cleaner_rejects_bad_bytes_and_enforces_limit(tmp_path, tail, truncated):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "output.jsonl"
    report = tmp_path / "report.json"
    source.write_bytes(b'{"text":"\xff"}\n{"text":"four"}\n' + tail)
    assert cleaner.main([
        "--input", str(source), "--output", str(output), "--report", str(report),
        "--max-output-chars", "4",
    ]) == 0
    stats = json.loads(report.read_text(encoding="utf-8"))
    assert stats["counts"]["invalid_json"] == 1
    assert stats["counts"]["invalid_utf8"] == 1
    assert stats["counts"]["accepted_chars"] == 4
    assert stats["truncated"] is truncated


def test_pretrain_cleaner_reports_format_control_rejections(tmp_path):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "output.jsonl"
    report = tmp_path / "report.json"
    source.write_text(
        '{"text":"valid"}\n{"text":"private\\u200b\\u200b\\u202e"}\n',
        encoding="utf-8",
    )
    assert cleaner.main(["--input", str(source), "--output", str(output), "--report", str(report)]) == 0
    stats = json.loads(report.read_text(encoding="utf-8"))
    assert stats["unicode_format_control_rejected"] == 1
    assert stats["unicode_format_control_counts"] == {"U+200B": 2, "U+202E": 1}
    assert stats["unicode_format_control_examples"][0]["line"] == 2
    assert stats["unicode_format_control_examples"][0]["offset"] == 7
    assert "private" not in report.read_text(encoding="utf-8")
    assert json.loads(output.read_text(encoding="utf-8")) == {"text": "valid"}


def test_workbook_sample_records_replacement_after_denial(tmp_path, monkeypatch):
    original = {"id": "https://example.org/original.jsonl", "kind": "url", "relation": "original"}
    replacement = {
        "id": "https://example.org/replacement.jsonl",
        "kind": "url",
        "relation": "replacement",
    }
    payload = b'{"text":"sample"}\n'

    class Response(io.BytesIO):
        status = 206
        headers = Message()
        headers["Content-Range"] = f"bytes 0-{len(payload) - 1}/{len(payload)}"
        headers["Content-Type"] = "application/jsonl"

    def request(url, headers, timeout):
        assert headers["Range"] == "bytes=0-1023"
        if url == original["id"]:
            raise HTTPError(url, 403, "denied", {}, None)
        return Response(payload)

    monkeypatch.setattr(workbook.hub, "_open_url", request)
    row = {
        "row": 11, "name": "test", "workbook_status": "", "workbook_links": [],
        "sources": [original, replacement],
    }
    result = workbook.probe(row, tmp_path, 1, None, 1024)
    assert result["status"] == "replacement_verified"
    assert result["source_index"] == 2
    assert result["sample_type"] == "complete_file"
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()
    assert "HTTP 403" in result["attempts"][0]["error"]


def test_workbook_rejects_html_and_lfs_pointers():
    with pytest.raises(ValueError, match="web page"):
        workbook.describe_payload(b"<!doctype html>", "data.json", "text/html", True)
    with pytest.raises(ValueError, match="Git LFS pointer"):
        workbook.describe_payload(
            b"version https://git-lfs.github.com/spec/v1\n", "data.pdf", "text/plain", True
        )


def test_cleaner_rejects_invalid_json_and_preserves_web_text(tmp_path):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "clean.jsonl"
    report = tmp_path / "report.json"
    text = "# 中文标题\n\n- 条目\n\n```python\nif True:\n    pass\n```\n\n$x = 1$"
    bad_rows = [
        '{"text":"first","text":"second"}',
        '{"text":"valid","score":NaN}',
        '{"text":"valid","score":Infinity}',
    ]
    source.write_text("\n".join([json.dumps({"text": text}), *bad_rows]) + "\n", encoding="utf-8")
    cleaner.main(["--input", str(source), "--output", str(output), "--report", str(report)])
    assert json.loads(output.read_text(encoding="utf-8")) == {"text": text}
    assert json.loads(report.read_text(encoding="utf-8"))["counts"]["invalid_json"] == 3
    assert next(iter_documents(source, text_field="text", txt_mode="line"))[1] == text
    for row in bad_rows:
        source.write_text(row + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="source.jsonl:1: invalid JSON"):
            list(iter_documents(source, text_field="text", txt_mode="line"))


def test_hf_credentials_are_limited_to_the_official_origin():
    downloader._validate_token_transport("https://huggingface.co", "test-token")
    with pytest.raises(ValueError, match="may only be sent"):
        downloader._validate_token_transport("https://mirror.example", "test-token")
    handler = downloader._SafeRedirectHandler()
    request = Request("https://huggingface.co/file", headers={"Authorization": "Bearer test-token"})
    redirected = handler.redirect_request(request, None, 302, "", {}, "https://cdn.example/file")
    assert redirected.get_header("Authorization") is None
    with pytest.raises(ValueError, match="plaintext"):
        handler.redirect_request(request, None, 302, "", {}, "http://huggingface.co/file")


def test_hf_unverified_data_and_report_paths(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_bytes(b"existing")
    records = [{"path": path.name}]
    assert downloader._local_completeness_report(tmp_path, records)["unverified_count"] == 1
    assert not downloader._local_completeness_report(tmp_path, records)["complete"]
    for collision in (path, path.with_suffix(".partial"), path / "report.json"):
        with pytest.raises(ValueError, match="conflict"):
            downloader._validate_unique_download_paths(tmp_path, records, collision)
    with pytest.raises(ValueError, match="parent"):
        downloader._validate_unique_download_paths(
            tmp_path, [{"path": "folder"}, {"path": "folder/file.jsonl"}]
        )
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize(
    ("size", "sha256", "error"),
    [(5, None, "Size mismatch"), (4, "0" * 64, "SHA256 mismatch")],
)
def test_hf_download_rejects_bad_size_or_digest(tmp_path, monkeypatch, size, sha256, error):
    response = io.BytesIO(b"abcd")
    response.status = 200
    response.headers = {"Content-Length": "4"}
    monkeypatch.setattr(downloader, "_open_url", lambda *_args, **_kwargs: response)
    with pytest.raises(RuntimeError, match=error):
        downloader._download_one(
            {"path": "file.jsonl", "size": size, "sha256": sha256},
            tmp_path, {}, 1, "https://huggingface.co/{path}",
        )
    assert not (tmp_path / "file.jsonl").exists()


@pytest.mark.parametrize("content_range", ["bytes 2-3/4", "bytes 1-2/4"])
def test_hf_resume_validates_range_before_writing(tmp_path, monkeypatch, content_range):
    output = tmp_path / "file.jsonl"
    partial = output.with_suffix(".partial")
    partial.write_bytes(b"ab")
    revision = "1" * 40
    _, resolve = downloader._build_hub_urls("owner/data", "https://huggingface.co", revision)
    record = {"path": output.name, "size": 4, "sha256": hashlib.sha256(b"abcd").hexdigest()}

    def open_range(url, headers, timeout, method):
        assert f"/resolve/{revision}/" in url
        assert headers["Range"] == "bytes=2-"
        response = io.BytesIO(b"cd")
        response.status = 206
        response.headers = {"Content-Range": content_range, "Content-Length": "2"}
        return response

    monkeypatch.setattr(downloader, "_open_url", open_range)
    if content_range == "bytes 2-3/4":
        assert downloader._download_one(record, tmp_path, {}, 1, resolve)[1] == "resumed"
        assert output.read_bytes() == b"abcd"
    else:
        with pytest.raises(RuntimeError, match="Content-Range"):
            downloader._download_one(record, tmp_path, {}, 1, resolve)
        assert partial.read_bytes() == b"ab"
        assert not output.exists()


def test_sft_parquet_preserves_training_messages_and_options(tmp_path):
    source = tmp_path / "train.jsonl"
    output = tmp_path / "train.parquet"
    row = {
        "messages": [
            {"role": "user", "content": "还剩几个？"},
            {"role": "assistant", "content": "3", "reasoning_content": "5 - 2"},
        ],
        "sft_options": {"truncation": "error"},
    }
    plain_row = {"messages": row["messages"][:1] + [{"role": "assistant", "content": "3"}]}
    source.write_text("\n".join(json.dumps(record) for record in (row, plain_row)), encoding="utf-8")

    convert_sft(["--input", str(source), "--output", str(output)])
    assert LocalSFT(output).rows == LocalSFT(source).rows
    convert_sft(["--input", str(tmp_path), "--output", str(output), "--overwrite"])
    assert LocalSFT(output).rows == LocalSFT(source).rows
    with pytest.raises(ValueError, match="expected rl.v1 Parquet"):
        MultiDomainTask(output)

    before = output.read_bytes()
    source.write_text(json.dumps(row) + '\n{"messages": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        convert_sft(["--input", str(source), "--output", str(output), "--overwrite"])
    assert output.read_bytes() == before


def test_rl_parquet_preserves_verifier_and_task_data(tmp_path):
    source = tmp_path / "train.jsonl"
    output = tmp_path / "train.parquet"
    source.write_text(
        json.dumps({
            "id": "math-1",
            "domain": "math",
            "prompt": "What is 5 minus 2?",
            "verifier": {"type": "math_answer", "expected": "3"},
            "metadata": {"curriculum": {"level": 1}},
        }),
        encoding="utf-8",
    )
    convert_rl(["--input", str(source), "--output", str(output)])
    task = MultiDomainTask(output)
    assert task.rows == MultiDomainTask(source).rows
    assert task.evaluate(task[0], "3")
    assert not task.evaluate(task[0], "4")

@pytest.mark.parametrize("digest_kind", ["sha256", "git_blob_sha1", "size"])
def test_download_retry_resumes_only_with_authenticated_digest(tmp_path, monkeypatch, digest_kind):
    body = b"abcdefgh"
    record = {"path": "fixture.jsonl", "size": len(body)}
    if digest_kind == "sha256":
        record["sha256"] = hashlib.sha256(body).hexdigest()
    elif digest_kind == "git_blob_sha1":
        record["git_blob_sha1"] = hashlib.sha1(b"blob 8\0" + body, usedforsecurity=False).hexdigest()

    class Interrupted(io.BytesIO):
        status = 200
        headers = {"Content-Length": "8"}

        def read(self, size=-1):
            if self.tell():
                raise OSError("simulated connection loss")
            return super().read(3)

    requests = []

    def open_fixture(url, headers, timeout, method):
        requests.append(headers.get("Range"))
        if len(requests) == 1:
            return Interrupted(body)
        if digest_kind == "size":
            response = io.BytesIO(body)
            response.status = 200
            response.headers = {"Content-Length": "8"}
        else:
            response = io.BytesIO(body[3:])
            response.status = 206
            response.headers = {"Content-Range": "bytes 3-7/8", "Content-Length": "5"}
        return response

    monkeypatch.setattr(downloader, "_open_url", open_fixture)
    resolve = "https://huggingface.co/{path}"
    delays = []
    monkeypatch.setattr(downloader.time, "sleep", delays.append)
    assert downloader._retry(
        lambda: downloader._download_one(record, tmp_path, {}, 1, resolve)
    )[1] == (
        "done" if digest_kind == "size" else "resumed"
    )
    assert len(delays) == 1
    assert requests == [None, None if digest_kind == "size" else "bytes=3-"]
    assert (tmp_path / record["path"]).read_bytes() == body
    if digest_kind == "size":
        (tmp_path / record["path"]).write_bytes(b"bad-data")
        assert downloader._download_one(record, tmp_path, {}, 1, resolve)[1] == "done"
        assert (tmp_path / record["path"]).read_bytes() == body
        assert requests == [None, None, None]
    else:
        assert downloader._download_one(record, tmp_path, {}, 1, resolve)[1] == "skip"
        assert len(requests) == 2


def test_hf_workbook_retries_and_replaces_manifest(tmp_path, monkeypatch):
    body = b"abcdefgh"
    digest = hashlib.sha256(body).hexdigest()
    commit = "a" * 40
    metadata_calls = []
    file_calls = []
    delays = []

    def metadata(repo, headers, timeout, host, revision):
        metadata_calls.append((host, headers.get("Authorization"), revision))
        return {"sha": commit, "siblings": [
            {"rfilename": "data/train.parquet", "lfs": {"size": len(body), "sha256": digest}},
            {"rfilename": "data/test.parquet", "size": len(body)},
        ]}

    def open_file(url, headers, timeout, method):
        file_calls.append(url)
        if len(file_calls) == 1:
            raise HTTPError(url, 429, "rate limited", {"Retry-After": "3"}, None)
        response = io.BytesIO(body)
        response.status = 200
        response.headers = {"Content-Length": str(len(body))}
        return response

    monkeypatch.delenv("HF_MIRROR_HOST", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(downloader, "_fetch_dataset_info", metadata)
    monkeypatch.setattr(downloader, "_open_url", open_file)
    monkeypatch.setattr(downloader.time, "sleep", delays.append)
    source = {"kind": "hf", "id": "org/repo", "pattern": "train", "revision": "release"}
    manifest = tmp_path / downloader.FULL_MANIFEST

    assert workbook.download_full(source, tmp_path, 1, "explicit", 1) == 0
    assert metadata_calls == [(downloader.DEFAULT_HUB_HOST, "Bearer explicit", "release")]
    assert len(file_calls) == 2
    assert all(f"/resolve/{commit}/data/train.parquet" in url for url in file_calls)
    assert delays == [3]
    report = json.loads(manifest.read_bytes())
    assert report["complete"]
    assert report["revision"] == commit
    assert report["requested_revision"] == "release"
    assert report["verified_files"][0]["download_status"] == "done"

    monkeypatch.setenv("HF_MIRROR_HOST", "https://mirror.invalid")
    assert workbook.download_full(source, tmp_path, 1, None, 1) == 0
    assert metadata_calls[-1] == ("https://mirror.invalid", None, "release")
    assert len(metadata_calls) == 2
    assert len(file_calls) == 2
    assert json.loads(manifest.read_bytes())["verified_files"][0]["download_status"] == "skip"


def test_hf_recovers_complete_partial_without_http(tmp_path, monkeypatch):
    body = b"already downloaded"
    record = {"path": "test.jsonl", "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    target = tmp_path / record["path"]
    partial = downloader._partial_output_path(target)
    partial.write_bytes(body)

    def unexpected_request(*args, **kwargs):
        pytest.fail("complete verified partial should be published without HTTP")

    monkeypatch.setattr(downloader, "_open_url", unexpected_request)
    assert downloader._download_one(record, tmp_path, {}, 1, "https://huggingface.co/{path}")[1] == "resumed"
    assert target.read_bytes() == body
    assert not partial.exists()


@pytest.mark.parametrize("mode, expected_turns", [("single_turn", 1), ("multi_turn", 2)])
def test_explicit_dialogue_turn_modes_keep_manual_splits(tmp_path, mode, expected_turns):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    for path, single, multi in (
        (train, "今天吃什么？", "它住在哪里？"),
        (val, "今天穿什么？", "列车何时到站？"),
    ):
        records = [
            {"prompt": single, "completion": "选择适合自己的即可。"},
            {"conversations": [
                {"from": "human", "value": multi},
                {"from": "gpt", "value": "请查看手册。"},
                {"from": "human", "value": f"能再解释一下吗？{multi}"},
                {"from": "gpt", "value": "手册有完整说明。"},
            ]},
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
    output = tmp_path / "prepared"
    report = prepare([train], output, val_inputs=[val], turn_mode=mode)
    assert report["turn_mode"] == mode
    assert report["counts"]["turn_mode_mismatch"] == 2
    for split, expected_source in (("train", train), ("val", val)):
        row = json.loads((output / f"{split}.jsonl").read_text())
        assert row["source"].startswith(str(expected_source))
        assert sum(message["role"] == "user" for message in row["messages"]) == expected_turns
