import hashlib
import json
import os
from collections import Counter

import pyarrow.parquet as pq
import pytest

from data.base import prepare_pretrain_data as prepare


def test_relative_parquet_output_can_leave_repository(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(prepare, "__file__", str(repo / "data" / "base" / "prepare_pretrain_data.py"))

    assert prepare._resolve_output_dir("../parquet") == tmp_path / "parquet"
    with pytest.raises(ValueError, match="outside the source repository"):
        prepare._resolve_output_dir("../repo/parquet")


@pytest.mark.parametrize(
    ("suffix", "raw", "mode", "expected"),
    [
        (".txt", "  中英\r\n\r尾  ".encode(), "document", ["  中英\r\n\r尾  "]),
        (".txt", "  中英\r\n\r尾  ".encode(), "line", ["  中英", "尾  "]),
        (
            ".jsonl",
            '{"text":"  中英  "}\r\n\r\n{"text":"尾"}'.encode(),
            "document",
            ["  中英  ", "尾"],
        ),
        (
            ".json",
            '[\r\n{"text":"中文"}, {"text":"English"}\r\n]'.encode(),
            "document",
            ["中文", "English"],
        ),
    ],
)
def test_stream_hashes_raw_bytes_and_keeps_document_semantics(
    tmp_path, suffix, raw, mode, expected
):
    source = tmp_path / f"source{suffix}"
    source.write_bytes(raw)
    digest = hashlib.sha256()
    docs = prepare.iter_documents(source, text_field="text", txt_mode=mode, digest=digest)
    assert [text for _, text in docs] == expected
    assert digest.hexdigest() == hashlib.sha256(raw).hexdigest()


def conversion_args(source, validation, output):
    return [
        "--train-input",
        str(source),
        "--val-input",
        str(validation),
        "--output-dir",
        str(output),
    ]


def test_conversion_preserves_raw_unicode(tmp_path):
    source = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.txt"
    output = tmp_path / "output"
    texts = ["valid", "e\u0301\u200btext"]
    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
    validation.write_text("validation", encoding="utf-8")
    assert prepare.main(conversion_args(source, validation, output)) == 0
    assert pq.read_table(output / "shard_00000.parquet")["text"].to_pylist() == texts


def test_clean_text_conversion_attests_reserved_token_removal(tmp_path):
    source = tmp_path / "train.txt"
    validation = tmp_path / "validation.txt"
    output = tmp_path / "output"
    source.write_text("中文 <|im_start|> 对话", encoding="utf-8")
    validation.write_text("保留的验证语料", encoding="utf-8")

    assert prepare.main([*conversion_args(source, validation, output), "--clean-text"]) == 0
    texts = pq.read_table(output / "shard_00000.parquet")["text"].to_pylist()
    assert len(texts) == 1 and "中文" in texts[0] and "<|im_start|>" not in texts[0]
    manifest = json.loads((output / prepare.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["reserved_token_strings_removed"] is True



@pytest.mark.parametrize(("verify", "reads"), [(False, 1), (True, 2)])
def test_conversion_reads_sources_once_unless_final_hash_requested(
    tmp_path, monkeypatch, verify, reads
):
    source = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.txt"
    raw = ('{"text":"中英 English"}\r\n' * 1000).encode()
    source.write_bytes(raw)
    validation.write_text("explicit validation", encoding="utf-8")
    seen = Counter()
    open_pinned_source = prepare._open_pinned_source

    def count_reads(path, signature):
        seen[path] += 1
        return open_pinned_source(path, signature)

    monkeypatch.setattr(prepare, "_open_pinned_source", count_reads)
    output = tmp_path / "output"
    args = conversion_args(source, validation, output)
    if verify:
        args.append("--verify-source-hash")
    assert prepare.main(args) == 0
    assert seen == {source: reads, validation: reads}
    records = json.loads((output / prepare.MANIFEST_FILENAME).read_text())["source_files"]
    assert records[0] == {
        "path": str(source),
        "roles": ["train"],
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_rejects_source_replaced_during_streaming(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"first\r\nsecond")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(source.read_bytes())
    docs = prepare.iter_documents(source, text_field="text", txt_mode="line")
    assert next(docs)[1] == "first"
    if os.name == "nt":
        source.rename(tmp_path / "pinned-original.txt")
    replacement.replace(source)
    with pytest.raises(RuntimeError, match="source file changed"):
        list(docs)


@pytest.mark.parametrize("change", ["rewrite", "add"])
def test_revalidates_source_metadata_and_membership_before_publish(tmp_path, monkeypatch, change):
    directory = tmp_path / "corpus"
    directory.mkdir()
    source = directory / "source.txt"
    source.write_text("original", encoding="utf-8")
    validation = tmp_path / "validation.txt"
    validation.write_text("explicit validation", encoding="utf-8")
    output = tmp_path / "output"
    validate_generated = prepare._validate_generated

    def mutate_after_conversion(staging):
        result = validate_generated(staging)
        if change == "rewrite":
            before = source.stat()
            source.write_text("modified", encoding="utf-8")
            os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        else:
            (directory / "added.txt").write_text("new input", encoding="utf-8")
        return result

    monkeypatch.setattr(prepare, "_validate_generated", mutate_after_conversion)
    with pytest.raises(RuntimeError, match="source file( set)? changed"):
        prepare.main(conversion_args(directory, validation, output))
    assert not output.exists()
    assert not list(tmp_path.glob(".output.staging.*"))


def test_clean_text_rejects_same_size_rewrite_with_unchanged_signature(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_text("original", encoding="utf-8")
    validation = tmp_path / "validation.txt"
    validation.write_text("explicit validation", encoding="utf-8")
    output = tmp_path / "output"
    validate_generated = prepare._validate_generated
    if os.name == "nt":
        from nanochat.data_quality import windows_source_identity

        signature = windows_source_identity.handle_signature
        monkeypatch.setattr(windows_source_identity, "handle_signature", lambda handle: (*signature(handle)[:3], 0, 0))
    else:
        signature = prepare.stat_signature
        monkeypatch.setattr(prepare, "stat_signature", lambda info: (*signature(info)[:3], 0, 0))

    def rewrite_after_conversion(staging):
        result = validate_generated(staging)
        source.write_text("modified", encoding="utf-8")
        return result

    monkeypatch.setattr(prepare, "_validate_generated", rewrite_after_conversion)
    with pytest.raises(RuntimeError, match="source SHA256 changed"):
        prepare.main([*conversion_args(source, validation, output), "--clean-text"])
    assert not output.exists()


def test_optional_final_hash_rejects_content_mismatch(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"current bytes")
    with pytest.raises(RuntimeError, match="source SHA256 changed"):
        prepare._rehash_source_snapshots(
            {source: prepare._source_signature(source)},
            {source: hashlib.sha256(b"other content").hexdigest()},
        )


def test_catalog_conversion_reuses_authenticated_stream_hash(tmp_path):
    from types import SimpleNamespace

    source = tmp_path / "catalog.jsonl"
    raw = '{"text":"中文 English"}\r\n'.encode()
    source.write_bytes(raw)
    logical_path = "catalog.jsonl"
    document_sha = "sha256:" + hashlib.sha256("中文 English".encode()).hexdigest()
    source_sha = hashlib.sha256(raw).hexdigest()
    snapshot = {
        "logical_path": logical_path,
        "bytes": len(raw),
        "lines": 1,
        "sha256": "sha256:" + source_sha,
    }
    context = {
        "source_paths": (source,),
        "logical_by_path": {source: logical_path},
        "snapshot_by_logical": {logical_path: snapshot},
        "documents_by_path": {
            logical_path: {
                1: {
                    "content_sha256": document_sha,
                    "normalized_sha256": document_sha,
                    "admission": {"status": "admitted"},
                    "split": "train",
                },
            },
        },
    }
    kept = []
    digests = {}
    options = {
        "train_writer": SimpleNamespace(add=kept.append),
        "val_writer": None,
        "deduplicator": SimpleNamespace(admit=lambda _: True),
        "args": SimpleNamespace(
            text_field="text", fim_config=SimpleNamespace(enabled=False), progress_every=0
        ),
        "counters": Counter(),
        "source_signatures": {source: prepare._source_signature(source)},
        "source_digests": digests,
    }
    prepare._write_catalog_sources(context, **options)
    assert kept == ["中文 English"]
    assert digests == {source: source_sha}
    snapshot["sha256"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="catalog source byte snapshot differs"):
        prepare._write_catalog_sources(context, **options)
