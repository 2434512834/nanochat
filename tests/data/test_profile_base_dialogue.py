import gzip
import hashlib
import io
import json
import sqlite3
from zipfile import ZipFile

import pytest

from data.base import profile_base_dialogue as profiler
from data.base.dialogue_profile_reader import array_items, iter_profile_records
from data.base.dialogue_profile_signals import Signals
from nanochat.fingerprints import sha256_file


def args_for(first, second, output, *extra):
    return ["--source", f"a={first}", "--source", f"b={second}", "--output-dir", str(output),
            "--batch-size", "1", *extra]


def test_json_stream_handles_boundaries_and_malformed_items(tmp_path):
    item = json.dumps({"messages": [{"role": "user", "content": "a" * 65500 + '",\\],['}]}).encode()
    payload = b"[" + item + b',broken,["one", "two"]]'
    path = tmp_path / "input.json"
    path.write_bytes(payload)
    rows = list(iter_profile_records(path))
    assert rows[0][2] == json.loads(item)
    assert rows[0][1] == "sha256:" + hashlib.sha256(item).hexdigest()
    assert rows[1][3] == "invalid_json"
    assert rows[2][2] == ["one", "two"]
    path.write_bytes(b'["one", "two"]')
    assert list(iter_profile_records(path))[0][2] == ["one", "two"]
    assert list(array_items(io.BytesIO(b" 1]"), b"")) == [b" 1"]


def test_signals_separate_language_script_and_content():
    signals = Signals(None, None, 4096, 16384)
    examples = {
        "这是一段简体文字": "han_simplified",
        "這是一段繁體文字": "han_traditional",
        "這是一段简体文字": "han_mixed",
        "山": "han_unknown",
        "This is some text.": "latin_evidence",
        "请解释 Python 数据类型": "han_latin_mixed",
        "日本語の文": "japanese_evidence",
        "한글 표현": "korean_evidence",
        "Русский текст": "other_letters",
        "12345": "digits_only",
        "！！": "symbols_only",
        " \t": "unknown",
    }
    for text, label in examples.items():
        assert signals.language([text])[0] == label


def test_profile_sources_resume_and_integrity(tmp_path, monkeypatch):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl.gz"
    messages = [
        {"role": "user", "content": "请解释 Python 数据类型"},
        {"role": "assistant", "content": "这是回答的第一部分。"},
        {"role": "assistant", "content": "这是回答的第二部分。"},
        {"role": "user", "content": "可否补充一个例子？"},
        {"role": "assistant", "content": "示例：\n\n\x60\x60\x60py\nx = 1\n\x60\x60\x60"},
    ]
    first_row = json.dumps({"messages": messages}).encode() + b"\n"
    different = json.dumps({"messages": [messages[0], {"role": "assistant", "content": "另一种回答"}]}).encode()
    first.write_bytes(first_row + b"malformed\n" + different + b"\n")
    with gzip.open(second, "wb") as handle:
        handle.write(first_row + b'{"messages":[{"role":[],"content":null},{"role":"user","content":""}]}\n')
    original = [sha256_file(path) for path in (first, second)]
    out = tmp_path / "profile"
    save = profiler.save_batch

    def interrupt(db, file_id, cursor, complete, *data):
        save(db, file_id, cursor, complete, *data)
        if file_id == 0 and cursor == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(profiler, "save_batch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        profiler.main(args_for(first, second, out, "--simulate-cleaning"))
    assert not out.exists()
    checkpoint = tmp_path / ".profile.checkpoint" / "state.sqlite"
    with sqlite3.connect(checkpoint) as db:
        assert db.execute("SELECT cursor FROM progress").fetchone() == (2,)
    first.write_bytes(first.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checkpoint"):
        profiler.main(args_for(first, second, out, "--simulate-cleaning"))
    first.write_bytes(first.read_bytes()[:-1])
    monkeypatch.setattr(profiler, "save_batch", save)
    profiler.main(args_for(first, second, out, "--simulate-cleaning"))
    assert [sha256_file(path) for path in (first, second)] == original
    with sqlite3.connect(checkpoint) as db:
        records = db.execute("SELECT file, line, raw_sha256 FROM record_index ORDER BY file, cursor").fetchall()
    assert len(records) == 5
    assert records[0] == (0, 1, "sha256:" + hashlib.sha256(first_row).hexdigest())
    assert records[3][2] == records[0][2]
    payload = json.loads((out / "profile.json").read_bytes())
    assert payload["dataset"]["counts"]["records"] == 5
    assert payload["dataset"]["counts"]["parse_failed"] == 1
    assert payload["dataset"]["counts"]["dialogues"] == 4
    assert payload["dataset"]["counts"]["messages"] == 14
    assert payload["dataset"]["turns"]["histogram"] == {"0": 1, "1": 1, "2": 2}
    assert payload["dataset"]["dialogue_rendered_tokens"] is None
    assert payload["duplication"]["exact"]["duplicate_occurrences"] == 1
    assert payload["duplication"]["normalized"]["duplicate_occurrences"] == 1
    assert payload["duplication"]["diverse_question_groups"] == 1
    assert {"level": "normalized", "source_a": "a", "source_b": "b", "shared_keys": 1} in (
        payload["duplication"]["cross_source"]
    )
    assert sum(source["metrics"]["counts"]["records"] for source in payload["sources"]) == 5
    observations = [json.loads(row) for row in (out / "abnormal_samples.jsonl").read_bytes().splitlines()]
    assert any(row["line"] == 2 and row["findings"][0]["category"] == "invalid_json" for row in observations)
    assert not any((out / name).exists() for name in ("train.jsonl", "val.jsonl", "rejected.jsonl"))
    with ZipFile(out / "language_distribution.xlsx") as book:
        xml = book.read("xl/worksheets/sheet1.xml")
        assert b"<autoFilter" in xml and b'state="frozen"' in xml
    profiler.main(["--verify", str(out)])
    plain = tmp_path / "repeated"
    profiler.main(args_for(first, second, plain, "--simulate-cleaning"))
    for name in ("profile.json", "abnormal_samples.jsonl", "language_distribution.xlsx"):
        assert (out / name).read_bytes() == (plain / name).read_bytes()
    (out / "profile.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        profiler.main(["--verify", str(out)])


def test_real_tokenizer_bundle_and_rendered_lengths(tmp_path):
    import tiktoken

    from nanochat.tokenizer.tokenizer import (
        RustBPETokenizer, SPLIT_PATTERN, TOKEN_BYTES_FILE, TOKENIZER_ADDED_TOKENS,
        load_tokenizer_from_dir, write_token_bytes_file,
    )

    bundle = tmp_path / "tokenizer"
    ranks = {bytes([byte]): byte for byte in range(256)}
    ranks[b"ab"] = 256
    tokenizer = RustBPETokenizer(tiktoken.Encoding(
        name="profile-test", pat_str=SPLIT_PATTERN, mergeable_ranks=ranks,
        special_tokens={name: 257 + i for i, name in enumerate(TOKENIZER_ADDED_TOKENS)},
    ))
    tokenizer.save_sidecars(bundle)
    (bundle / "tokenizer_meta.json").write_text(json.dumps(tokenizer.core_metadata()), encoding="utf-8")
    structural = {tokenizer.encode_special(name) for name in tokenizer.get_structural_special_tokens()}
    write_token_bytes_file(bundle / TOKEN_BYTES_FILE, [
        0 if token in structural else len(tokenizer.decode_single_token_bytes(token))
        for token in range(tokenizer.get_vocab_size())
    ])
    loaded, _ = load_tokenizer_from_dir(bundle)
    path = tmp_path / "dialogue.json"
    path.write_text('["ab", "好"]', encoding="utf-8")
    out = tmp_path / "profile"
    args = ["--input", str(path), "--output-dir", str(out), "--tokenizer-dir", str(bundle),
            "--sequence-length", "1", "--token-frequencies", "--tokenizer-fingerprint"]
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        profiler.main([*args, "sha256:" + "0" * 64])
    profiler.main([*args, loaded.semantic_fingerprint])
    metrics = json.loads((out / "profile.json").read_bytes())["dataset"]
    assert metrics["message_tokens"]["total"] == 4
    assert metrics["message_language_distribution"]["latin_evidence"]["tokens"] == 1
    assert metrics["token_id_by_role_user"] == {"256": 1}
    assert metrics["token_frequency_summary"]["used_ids"] == 4
    assert sum(metrics["token_id_frequency"].values()) == 4
    assert sum(row["tokens"] for row in metrics["message_quality_buckets"]["whitespace"]) == 4
    assert metrics["dialogue_content_tokens"]["p99"] == 4
    assert metrics["dialogue_rendered_tokens"]["p95"] == len(loaded.encode_ordinary("用户：\nab\n\n助手：\n好"))
    assert metrics["dialogue_rendered_tokens"]["over_window"] == 1
    assert metrics["training_windows"][0]["one_window_excess_tokens"] == metrics["dialogue_rendered_tokens"]["total"]
    (bundle / TOKEN_BYTES_FILE).write_bytes(b"bad")
    args[3] = str(tmp_path / "corrupt-profile")
    with pytest.raises(ValueError, match="token_bytes"):
        profiler.main([*args, loaded.semantic_fingerprint])


def test_belle_parquet_text_signals_and_partial_gzip(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as parquet

    path = tmp_path / "belle.parquet"
    parquet.write_table(pa.table({
        "instruction": ["Human: 请给出式子\nAssistant: $x=1$\nHuman: 再给一个"],
        "input": [""],
        "output": ["\ufeff\ufffd\x00 \x60\x60\x60py\nprint(1)\n\x60\x60\x60\n\n🙂 https://example.org"],
    }), path)
    broken = tmp_path / "broken.jsonl.gz"
    broken.write_bytes(gzip.compress(b'["long question", "long answer"]\n')[:-4])
    output = tmp_path / "partial"
    with pytest.raises(SystemExit) as result:
        profiler.main(args_for(path, broken, output, "--long-message", "24"))
    assert result.value.code == 1
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["status"] == "partial"
    stats = json.loads((output / "profile.json").read_bytes())["dataset"]
    assert stats["counts"]["file_read_error"] == 1
    assert stats["turns"]["histogram"] == {"1": 1, "2": 1}
    for flag in ("bom", "replacement_character", "illegal_control", "long_message", "math",
                 "code", "emoji", "url"):
        assert stats["message_flags"][flag] == 1
    profiler.main(["--verify", str(output)])


def test_download_report_split_coverage_and_weighted_buckets(tmp_path):
    from data.acquisition.download_hf_dataset_full import _local_completeness_report

    root = tmp_path / "download"
    root.mkdir()
    train = root / "train-0.jsonl"
    train.write_text(json.dumps(["1234", "a\na", ""]) + "\n", encoding="utf-8")
    validation = root / "validation-0.jsonl"
    validation.write_text(json.dumps(["question", "answer"]) + "\n", encoding="utf-8")
    check = _local_completeness_report(root, [
        {"path": train.name, "size": train.stat().st_size, "sha256": sha256_file(train)},
        {"path": "train-1.jsonl", "size": 123},
        {"path": validation.name, "size": validation.stat().st_size, "sha256": sha256_file(validation)},
    ])
    check.update(repo_id="test/dialogues", revision="a" * 40, requested_revision="main")
    check_path = tmp_path / "check.json"
    check_path.write_text(json.dumps(check), encoding="utf-8")
    output = tmp_path / "profile"
    with pytest.raises(SystemExit) as error:
        profiler.main(["--download-report", str(check_path), "--download-root", str(root),
                       "--split", "train=train-*.jsonl", "--split", "validation=validation-*.jsonl",
                       "--output-dir", str(output)])
    assert error.value.code == 1
    report = json.loads((output / "profile.json").read_bytes())
    train_stats, validation_stats = report["splits"]
    assert report["download_source"]["revision"] == "a" * 40
    assert train_stats["shard_coverage_ratio"] == 0.5
    assert train_stats["record_coverage_ratio"] is None
    assert train_stats["records_read"] == 1
    assert train_stats["shards"][1]["status"] == "missing"
    assert validation_stats["shard_coverage_ratio"] == 1
    metrics = train_stats["metrics"]
    digit_buckets = metrics["message_quality_buckets"]["digits"]
    assert digit_buckets[-2] == {"lower_percent": 100, "upper_percent_exclusive": None,
                                "messages": 1, "characters": 4, "tokens": None}
    assert digit_buckets[-1]["messages"] == 1
    assert metrics["message_quality_buckets"]["repeated_line_characters"][3]["messages"] == 1
    assert metrics["length_buckets"]["message_characters"][0]["count"] == 1
    assert metrics["length_buckets"]["message_tokens"] is None
    with ZipFile(output / "source_distribution.xlsx") as book:
        assert b"Split coverage" in book.read("xl/workbook.xml")
    profiler.main(["--verify", str(output)])

    train.write_bytes(train.read_bytes().replace(b"1234", b"4321"))
    stale = tmp_path / "stale"
    with pytest.raises(SystemExit) as error:
        profiler.main(["--download-report", str(check_path), "--download-root", str(root),
                       "--split", "train=train-*.jsonl", "--output-dir", str(stale)])
    assert error.value.code == 1
    split = json.loads((stale / "profile.json").read_bytes())["splits"][0]
    assert split["profiled_shards"] == 0
    assert split["records_read"] == 0
    assert split["shards"][0]["status"] == "changed_now"


def test_structure_safety_repetition_and_thresholds(tmp_path):
    source = tmp_path / "conversations.jsonl"
    secret_example = "synthetic-password-example"
    row = {"messages": [
        {"role": "user", "content": "今天天气怎么样？\n\n下一句"},
        {"role": "assistant", "content": "aaaaa"},
        {"role": "user", "content": "那明天呢？"},
        {"role": "assistant", "content": "aaaaa"},
        {"role": "user", "content": "另一个问题？"},
        {"role": "assistant", "content": " "},
        {"role": "system", "content": f"password={secret_example}"},
    ]}
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "report"
    profiler.main(["--input", str(source), "--output-dir", str(out)])
    report = json.loads((out / "profile.json").read_bytes())
    metrics = report["dataset"]
    assert report["sources"][0]["files"][0]["metrics"] == metrics
    assert metrics["role_summary"]["assistant"]["empty_messages"] == 1
    assert metrics["qa_counts"]["answered_user_blocks"] == 2
    assert metrics["unanswered_user_block_ratio"] == pytest.approx(1 / 3)
    assert metrics["dialogue_flags"]["repeated_answer_on_next_turn"] == 1
    assert metrics["text_structure_counts"]["blank_lines"] == 2
    assert metrics["paragraphs_per_message"]["histogram"]["2"] == 1
    assert metrics["text_structure_counts"]["sentences_with_terminal_punctuation"] == 3
    assert metrics["safety_message_categories"] == {"secret": 1}
    assert metrics["safety_message_severities"] == {"high": 1}
    threshold = metrics["threshold_simulation"]["character_ngram_3"][2]
    assert threshold["threshold_percent"] == 50
    assert threshold["matched"]["messages"] == 2
    assert metrics["rank_correlations"]["character_ngram_3"]["pairs"] == 6
    for name in ("profile.json", "abnormal_samples.jsonl"):
        assert secret_example not in (out / name).read_text(encoding="utf-8")
    with ZipFile(out / "text_quality.xlsx") as book:
        xml_parts = [book.read(name) for name in book.namelist() if name.endswith(".xml")]
        assert not any(secret_example.encode() in part for part in xml_parts)


def test_optional_language_identification_with_real_profiles(tmp_path):
    pytest.importorskip("langdetect")
    source = tmp_path / "languages.jsonl"
    source.write_text(json.dumps([
        "这是一段中文说明，用来检查语言识别是否能够正确区分中文文本。"
        "\n\nThis is a long English paragraph about the language of this conversation.",
        "好",
    ]) + "\n", encoding="utf-8")
    out = tmp_path / "report"
    profiler.main(["--input", str(source), "--output-dir", str(out), "--language-id"])
    metrics = json.loads((out / "profile.json").read_bytes())["dataset"]
    assert metrics["paragraph_detected_languages"] == {"en": 1, "unknown": 1, "zh-cn": 1}
    assert metrics["dialogue_detected_language_groups"] == {"en+zh-cn": 1}
    assert metrics["message_detected_languages"]["unknown"] == 1


def test_chinese_corpus_signals_and_cleaning_trial_match_production(tmp_path):
    from data.base.prepare_base_dialogue import prepare

    source = tmp_path / "chinese.jsonl"
    rows = [
        ["天气怎么样？", "还好。", "明天呢？", "还好。"],
        ["天气怎么样？", "还好。", "明天呢？", "还好。"],
        ["歡迎來到這裡。", "好的。", "你看到了什么？", "好的。"],
        ["[图片] 加微信领取优惠券\u200b\u200d\ue000&amp; １２３", "好的。"],
        {"synthetic": True, "id": "sample", "messages": [
            {"role": "user", "content": "𠮷和汉"},
            {"role": "assistant", "content": "登录后查看全文（"}]},
    ]
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    before = sha256_file(source)
    reference = tmp_path / "han.txt"
    reference.write_text("天 汉 龘\n", encoding="utf-8")
    output = tmp_path / "profile"
    profiler.main(["--input", str(source), "--output-dir", str(output), "--simulate-cleaning",
                   "--common-han-file", str(reference), "--batch-size", "2"])
    profile = json.loads((output / "profile.json").read_bytes())
    summary = profile["dataset"]
    assert summary["han_frequency"]["天"] == 4
    assert summary["han_summary"]["reference_coverage"]["present"] == 2
    assert summary["corpus_characters"]["han_outside_basic_block"] == 1
    assert summary["corpus_characters"]["fullwidth_form"] >= 3
    assert summary["message_flags"]["marketing_phrase"] == 1
    assert summary["message_flags"]["attachment_placeholder"] == 1
    assert summary["message_flags"]["zero_width_joiner"] == 1
    assert summary["message_flags"]["private_use"] == 1
    assert summary["message_flags"]["unbalanced_punctuation"] == 1
    assert summary["upstream_synthetic_declaration"] == {"synthetic": 1, "unknown": 4}
    assert summary["generic_replies"]["messages"] == 7
    assert profile["duplication"]["answer_block_concentration"]["top_answer_ratio"] == 0.5
    assert sha256_file(source) == before
    assert not (output / "train.jsonl").exists()

    expected = prepare([source], tmp_path / "production", source_format="auto", val_ratio=0, seed=0)["counts"]
    simulation = profile["cleaning_simulation"]
    assert simulation["counts"] == {"input": 5, "retained": expected["train"], "rejected": 4}
    assert {reason: row["records"] for reason, row in simulation["first_rejection"].items()} == {
        key: count for key, count in expected.items() if key not in ("input", "train", "val")
    }
    assert simulation["retained_rendered_tokens"] is None
    assert simulation["profile_signal_combinations"]["marketing_phrase + private_use"] == 1
    profiler.main(["--verify", str(output)])
