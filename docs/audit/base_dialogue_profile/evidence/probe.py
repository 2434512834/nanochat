"""Reproducible phase-one observations. Run from the repository root in WSL."""

import argparse
import contextlib
import csv
import errno
import gzip
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import traceback
from collections import Counter
from unittest.mock import patch

from data.base import profile_base_dialogue as profile
from data.base import dialogue_profile_report as publisher
from data.base import prepare_base_dialogue as formal
from data.base.dialogue_cleaner import DialogueCleaner, DialogueDedup
from data.base.dialogue_language_composition import LanguageComposition
from data.base.dialogue_profile_near import screen, shingle_set, signature
from data.base.dialogue_profile_quality import language_detector
from data.base.dialogue_profile_reader import iter_profile_records
from data.base.dialogue_profile_signals import Signals
from data.base.dialogue_script import DialogueScript
from data.base.semantic_audit_inputs import sample_texts
from nanochat.fingerprints import sha256_file


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_rows(path, values):
    path.write_text("".join(dump(x) + "\n" for x in values), encoding="utf-8")
    return path


def dialogue(first="解释一个简单例子？", answer="先列出条件。", follow="还有什么？", last="最后验证结果。"):
    return {"messages": [{"role": role, "content": value} for role, value in zip(
        ("user", "assistant", "user", "assistant"), (first, answer, follow, last), strict=True)]}


def attempt(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (Exception, SystemExit) as exc:
        return {"type": type(exc).__name__, "detail": str(exc), "errno": getattr(exc, "errno", None)}
    return {"type": "ok"}


def arguments(path, out, *extra):
    return ["--input", str(path), "--output-dir", str(out), "--batch-size", "2", *extra]


def inspect_report(out):
    return load(out / "manifest.json")["status"], load(out / "profile.json")


def database(out):
    return out.parent / ("." + out.name + ".checkpoint") / "state.sqlite"


def readers(root):
    good = dialogue()
    raw = dump(good).encode()
    test_files = {
        "empty.json": b"",
        "empty-array.json": b"[]",
        "lccc.json": '["你好", "你好呀", "继续？", "可以"]'.encode(),
        "nested.json": dump({"data": [good, good], "description": "wrapped"}).encode(),
        "trailing-comma.json": b"[" + raw + b",]",
        "truncated.json": b"[" + raw + b"," + raw[:12],
        "large.json": dump([dialogue("中" * 100_000), good]).encode(),
        "lines.jsonl": b"\xef\xbb\xbf" + raw + b"\n\n{\n\xff\nnull\n{}\n"
        + dump({"messages": [{"role": "user", "content": 4}]}).encode() + b"\n"
        + raw + b"\n" + raw + b"\n" + raw,
        "empty.jsonl": b"",
        "valid.jsonl.gz": gzip.compress(raw + b"\n" + raw + b"\n"),
        "truncated.jsonl.gz": gzip.compress(raw + b"\n")[:-8],
        "empty.csv": b"",
        "ragged.csv": b"a,b\n1\n",
        "invalid-utf8.csv": b"messages\n\xff\n",
        "corrupt.parquet": b"invalid parquet",
        "bad-role.jsonl": b'{"messages":[{"role":[],"content":"role with a wrong type"}]}\n',
    }
    for name, data in test_files.items():
        (root / name).write_bytes(data)
    with (root / "valid.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["messages"])
        writer.writeheader()
        writer.writerow({"messages": dump(good["messages"])})
        writer.writerow({"messages": "[broken"})
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist([good, good, {"messages": None}, {"messages": []}]), root / "valid.parquet")
    findings = {}
    names = [*test_files, "valid.csv", "valid.parquet"]
    for idx, name in enumerate(names):
        source = root / name
        out = root / f"r{idx}"
        result = attempt(profile.main, arguments(source, out))
        result["published"] = out.exists()
        if out.exists():
            result["status"], report = inspect_report(out)
            result["counts"] = report["dataset"]["counts"]
            result["duplicates"] = report["duplication"]["exact"]
        findings[name] = result
    wrapped = root / "nested.json"
    assert len(list(formal.iter_records(wrapped))) == 2
    assert len(list(iter_profile_records(wrapped))) == 1
    out = root / "wrapped-sim"
    profile.main(arguments(wrapped, out, "--simulate-cleaning"))
    findings["same_wrapper_simulation"] = inspect_report(out)[1]["cleaning_simulation"]["counts"]
    assert findings["nested.json"]["counts"]["dialogues"] == 0
    assert findings["same_wrapper_simulation"] == {"input": 2, "retained": 1, "rejected": 1}
    assert findings["trailing-comma.json"]["status"] == "complete"
    assert findings["truncated.json"]["status"] == "partial"
    assert findings["valid.parquet"]["counts"]["records"] == 4
    assert findings["valid.csv"]["counts"]["parse_failed"] == 1
    assert findings["lines.jsonl"]["counts"]["records"] == 10
    assert findings["large.json"]["counts"]["dialogues"] == 2
    assert findings["bad-role.jsonl"]["type"] == "TypeError" and not findings["bad-role.jsonl"]["published"]
    pretty = root / "bytes-vs-object.json"
    pretty.write_bytes(b"[" + raw + b", " + raw + b"]")
    fingerprints = {}
    for mode, options in (("plain", []), ("simulate", ["--simulate-cleaning"])):
        directory = root / f"fingerprint-{mode}"
        profile.main(arguments(pretty, directory, *options, "--semantic-sample-per-stratum", "2"))
        sample = load(directory / "semantic_sample.json")
        fingerprints[mode] = {"exact": inspect_report(directory)[1]["duplication"]["exact"],
                              "replay": attempt(lambda: list(sample_texts(sample)))}
    assert fingerprints["plain"]["exact"]["duplicate_occurrences"] == 0
    assert fingerprints["simulate"]["exact"]["duplicate_occurrences"] == 1
    assert fingerprints["plain"]["replay"]["type"] == "ok"
    assert "sample record hash mismatch" in fingerprints["simulate"]["replay"]["detail"]
    findings["same_json_domains"] = fingerprints
    size = 33 * 1024 * 1024
    oversized = root / "oversized.json"
    with oversized.open("wb") as handle:
        handle.write(b'[{"messages":[{"role":"user","content":"')
        for _ in range(33):
            handle.write(b"a" * (1024 * 1024))
        handle.write(b'"}]}]')
    findings["oversized_reader_only"] = {}
    for name, reader in (("profile", iter_profile_records), ("formal", formal.iter_records)):
        started = perf_counter()
        (_, _, value, error), = reader(oversized)
        assert error is None and len(value["messages"][0]["content"]) == size
        findings["oversized_reader_only"][name] = {"body_bytes": size, "seconds": perf_counter() - started}
    large_csv = root / "oversized.csv"
    limit = csv.field_size_limit()
    large_csv.write_bytes(b"messages\n" + b"x" * (limit + 1) + b"\n")
    csv_limit = attempt(lambda: list(formal.iter_records(large_csv)))
    assert "field larger than field limit" in csv_limit["detail"]
    findings["oversized_reader_only"]["csv"] = {"field_limit_bytes_in_ascii_case": limit, "result": csv_limit}
    return findings


def languages(root):
    samples = [
        ("simplified", "我们正在测试这个语言模型，今天下午继续完成数据检查。", "zh"),
        ("traditional", "我們正在測試這個語言模型，今天下午繼續完成資料檢查。", "zh"),
        ("mixed_han", "這个測试同時混用简体与繁體寫法。", "zh"),
        ("technical", "今天使用 CUDA 训练模型，接下来用 PyTorch 检查张量形状。", "zh"),
        ("proper_name", "我们使用 Visual Studio Code 来查看训练日志。", "zh"),
        ("bilingual", "我们正在检查数据。 This example contains a complete English sentence.", "zh+en"),
        ("english", "The package contains a small example and detailed installation instructions.", "en"),
        ("japanese", "東京では今日は雨が降っています。明日も傘が必要です。", "ja"),
        ("japanese_han", "東京都千代田区丸の内".replace("の", ""), "ja"),
        ("korean", "오늘은 한국어 문장을 읽고 내용을 꼼꼼하게 확인합니다.", "ko"),
        ("spanish", "Esta mañana revisamos los documentos y encontramos varios errores.", "es"),
        ("russian", "Сегодня мы внимательно проверили результаты анализа данных.", "ru"),
        ("chinese_code", "变量 = 3\n打印(变量)", "nonprose"),
        ("sql", "SELECT 用户名 FROM accounts WHERE id = 1;", "nonprose"),
        ("json", '{"状态":"完成","value":42}', "nonprose"),
        ("math", "x^2 + y^2 = z^2", "nonprose"),
        ("fenced", "```python\nprint('生成参数')\n```", "nonprose"),
        ("short", "好", "zh"),
        ("digits_emoji", "123 😃", "nonprose"),
        ("ambiguous", "山", "unknown"),
    ]
    detector = language_detector()
    script = DialogueScript()
    off, on = LanguageComposition(script, None, .15), LanguageComposition(script, detector, .15)
    result = []
    for key, text, gold in samples:
        labels, codes = on.message(text)
        disabled_labels, _ = off.message(text)
        result.append(dict(id=key, text=text, gold=gold, script=script.classify_script([text])[0],
                           raw_detector=detector(text), labels=sorted(labels), codes=sorted(codes),
                           disabled_labels=sorted(disabled_labels)))
    expected = {entry["id"]: entry for entry in result}
    assert any("chinese" in label for label in expected["japanese_han"]["disabled_labels"])
    assert "unknown_chinese_script" in expected["ambiguous"]["labels"]
    assert expected["digits_emoji"]["labels"] == ["no_natural_language"]
    source = write_rows(root / "langs.jsonl", [dict(messages=[
        dict(role="system", content="English system instructions describing the task."),
        dict(role="user", content=samples[0][1]),
        dict(role="assistant", content="  "), dict(role="assistant", content="123 😃")])])
    for mode in ("off", "on"):
        out = root / mode
        profile.main(arguments(source, out, *(["--language-id"] if mode == "on" else [])))
        summary = inspect_report(out)[1]["dataset"]["language_composition"]
        assert summary["valid_messages"] == 2 and summary["by_role"]["system"]["valid_messages"] == 1
        assert summary["no_natural_language_ratio"] == .5
        if mode == "off":
            assert summary["english_count"] is None and summary["unknown_language_count"] is None
    return result


def quality(root):
    source = write_rows(root / "quality.jsonl", [{"messages": [
        {"role": "user", "content": "甲。\n\n甲。"},
        {"role": "assistant", "content": "aaaa"},
        {"role": "user", "content": " "},
        {"role": "assistant", "content": ""},
    ]}])
    out = root / "report"
    profile.main(arguments(source, out))
    data = inspect_report(out)[1]["dataset"]
    assert data["message_characters"]["total"] == 11
    assert data["text_structure_counts"]["sentences"] == 3
    assert data["ngram_repetition"]["character_ngram_2"] == {
        "positions": 7, "repeated_positions": 3, "eligible_messages": 2, "repeated_position_ratio": 3 / 7}
    assert data["length_buckets"]["message_characters"][0]["count"] == 1
    blank = inspect_report(out)[1]["duplication"]["message"]
    assert blank["duplicate_occurrences"] == 1
    positives = {}
    for key, content in {
        "code": "```python\ndef check(n):\n    return n > 0\n```",
        "math": "$x^2 + y^2 = z^2$", "markdown": "# Title\n\n- Example",
        "short": "好", "template": "--------------------", "nonsense": "啊啊啊啦噜叭咕",
        "long": "这是一段需要人工审阅的说明。" * 450, "whitespace": " \t\n",
    }.items():
        row = dialogue(answer=content)
        flags = []
        Signals(None, None, 4096, 16384).inspect(row["messages"], Counter(),
                                                lambda *flag: flags.append(flag))
        cleaned = DialogueCleaner(ignored_rules=formal.language_filter_options("all")[0]).clean(row, "auto")
        positives[key] = {"message_flags": [flag[0] for flag in flags if flag[1:] == ("message", 2)],
                          "dialogue_flags": [flag[0] for flag in flags if flag[1] == "dialogue"],
                          "cleaning_reason": cleaned.reason, "cleaning_review_flags": cleaned.review_flags}
    assert positives["template"]["cleaning_reason"] is None
    assert positives["whitespace"]["cleaning_reason"] == "invalid_text"
    assert all(positives[k]["cleaning_reason"] is None for k in ("code", "math", "markdown", "short"))
    return {"counts": data["counts"], "ngram_repetition": data["ngram_repetition"],
            "structure": data["text_structure_counts"], "qa": data["qa_counts"], "message_duplicates": blank,
            "quality_buckets": {key: [x for x in data["message_quality_buckets"][key] if x["messages"]]
                                for key in ("whitespace", "repeated_sentences", "repeated_paragraph_characters")},
            "controls": positives}


# Labels are assigned from the intended edit and meaning before running the matcher.
def near_duplicates(root):
    first = "为避免容器重启导致缓存丢失，请将目录挂载到持久存储，并在更新镜像前验证备份。"
    second = "检查服务重启后的日志，确认数据库连接和应用配置仍然有效。"
    prefix = ("请阅读以下通用说明。处理之前先记录当前配置，保存附件，并向值班同事确认。"
              "完成后写下检查结果，记录测试时间，再复核运行日志。"
              "测试条件包括工作室的湿度、记录设备的型号以及连接状态。"
              "同组成员应分别检查每个步骤，确保报告能够对应此前的版本。")
    cases = [
        ("one_edit", first, first.replace("镜像前", "镜像之前"), True),
        ("two_edits", first, first.replace("缓存", "数据").replace("更新镜像", "升级镜像"), True),
        ("spacing", first, first.replace("缓存丢失", "缓存 丢失"), True),
        ("order", first + second, second + first, True),
        ("paraphrase", first, "把缓存文件放在持久卷里，重启容器就不会清空。部署新版前先试着恢复备份。", True),
        ("latin_typos", "Please inspect the local report before publishing the configuration changes.",
         "Please inspect the local report before publishing the configuration change.", True),
        ("boilerplate", prefix + "真正任务是修补破损的木窗。", prefix + "真正任务是预约图书馆座位。", False),
        ("inverted", prefix + "最终要求：允许公开汇总结果。", prefix + "最终要求：不允许公开汇总结果。", False),
        ("value", prefix + "本车间测得上限为 19 毫米。", prefix + "本车间测得上限为 91 毫米。", False),
        ("unrelated", first, "请解释古典音乐中变奏曲与奏鸣曲的结构区别，并给出两个例子。", False),
        ("short_different", "去吗", "不去", False),
        ("short", "行吗", "行么", True),
    ]

    def insert(db, file_id, content, normalized):
        simhash, blob = signature([{"role": "user", "content": content}])
        db.execute("INSERT INTO record_index (file, cursor, line, normalized_sha256, near_simhash, near_shingles) "
                   "VALUES (?, 1, 1, ?, ?, ?)", (file_id, normalized, simhash, blob))
        return simhash, blob

    def run(contents, limit=500, splits=None):
        if splits is None:
            splits = ["train", *(["val"] * (len(contents) - 1))]
        with contextlib.closing(sqlite3.connect(":memory:")) as db:
            profile.open_state(db, "pair")
            sigs = [insert(db, i, content, key) for i, (content, key) in enumerate(contents)]
            findings = screen(db, [dict(source=str(i), path=str(i), split=split)
                                   for i, split in enumerate(splits)], 7, .80, limit)
        return findings, sigs

    results = []
    for name, left, right, gold in cases:
        finding, ((hash_a, blob_a), (hash_b, blob_b)) = run([(left, "a"), (right, "b")])
        a, b = shingle_set(blob_a or b""), shingle_set(blob_b or b"")
        results.append({"id": name, "left": left, "right": right, "gold": gold,
                        "predicted": finding["confirmed_pairs"] == 1,
                        "hamming": (int(hash_a, 16) ^ int(hash_b, 16)).bit_count() if hash_a and hash_b else None,
                        "jaccard": len(a & b) / len(a | b) if a | b else None})
    tp = sum(row["gold"] and row["predicted"] for row in results)
    fp = sum(not row["gold"] and row["predicted"] for row in results)
    fn = sum(row["gold"] and not row["predicted"] for row in results)
    tn = len(results) - tp - fp - fn
    assert fn > 0
    clipped, _ = run([(first, "a"), (first, "b"), (first, "c")], 1)
    unlimited, _ = run([(first, "a"), (first, "b"), (first, "c")])
    assert clipped["status"] == "candidate_limit_reached" and clipped["confirmed_pairs"] == 2
    assert unlimited["confirmed_pairs"] == 3
    representative, _ = run([(first + second, "a"), (second + first, "b"), (first + second, "a")],
                           splits=["train", "train", "val"])
    assert representative["confirmed_pairs"] == 1 and representative["cross_split_pairs_by_representative"] == []
    assert representative["eligible_records"] == 3 and representative["unique_screened_dialogues"] == 2
    source = write_rows(root / "surrogate.jsonl", [])
    source.write_bytes(b'{"messages":[{"role":"user","content":"prefix long enough to compare\\ud800"}]}\n')
    surrogate = attempt(profile.main, arguments(source, root / "surrogate-near", "--near-duplicates"))
    plain = attempt(profile.main, arguments(source, root / "surrogate-plain"))
    return {"pairs": results, "matrix": dict(tp=tp, fp=fp, fn=fn, tn=tn),
            "recall": tp / (tp + fn), "precision": tp / (tp + fp), "false_positive_rate": fp / (fp + tn),
            "candidate_limit": {"clipped": clipped, "unlimited": unlimited},
            "representative": representative, "surrogate": {"near": surrogate, "plain": plain}}


def parity(root):
    base = dialogue("原始 提问？")
    bad_role = dialogue("角色错误？")
    bad_role["messages"][0]["role"] = "tool"
    bad_content = dialogue("类型错误？", 17)
    joined = dialogue("测试连续角色？")
    joined["messages"].insert(1, {"role": "user", "content": "补充约束。"})
    original = [base, base, dialogue("原始  提问？"), dialogue("类型正常？", " "), bad_role, bad_content,
                {"messages": base["messages"][:2]}, joined, dialogue("繁體字回覆？"),
                dialogue("测试邮箱 sample.reader@example.com"), dialogue("今日はお元気ですか？"),
                dialogue("公式示例？", "$x^2+y^2=z^2$"), dialogue("代码示例？", "`result = a + b`")]
    train = write_rows(root / "train.jsonl", original)
    with train.open("ab") as fp:
        fp.write(b'{broken}\n')
    val = write_rows(root / "val.jsonl", [dialogue("这是独立验证集问题。")])
    outcome = {}
    for mode in ("all", "zh_preferred", "zh_only"):
        policy = root / f"policy-{mode}.json"
        policy.write_text(dump({"language_policy": mode}), encoding="utf-8")
        out, sim = root / f"formal-{mode}", root / f"sim-{mode}"
        cleaner_calls = {True: [], False: []}
        dedup_calls = {True: [], False: []}
        original_clean, original_dedup = DialogueCleaner.clean_messages, DialogueDedup.add

        def capture_clean(self, *args, **kwargs):
            result = original_clean(self, *args, **kwargs)
            cleaner_calls[self.observe].append({key: getattr(result, key) for key in (
                "reason", "messages", "rendered_text", "dialogue_id", "normalized_id", "group_prompt",
                "turns", "review_flags", "rendered_tokens")})
            return result

        def capture_dedup(self, digest, normalized, group, split, row=None):
            decision = original_dedup(self, digest, normalized, group, split, row)
            dedup_calls[self.observe].append((digest, normalized, group, split, decision.reason,
                                             decision.representative, decision.cross_split))
            return decision

        with patch.object(DialogueCleaner, "clean_messages", capture_clean), patch.object(DialogueDedup, "add", capture_dedup):
            actual = formal.prepare([train], out, source_format="auto", val_inputs=[val], language_policy=mode)
            profile.main(["--split-input", f"val={val}", "--split-input", f"train={train}",
                          "--output-dir", str(sim), "--simulation-policy", str(policy),
                          "--compare-cleaning-report", str(out / "cleaning_report.json")])
        assert cleaner_calls[True] == cleaner_calls[False]
        assert dedup_calls[True] == dedup_calls[False]
        with contextlib.closing(sqlite3.connect(database(sim))) as db:
            payloads = {(train if file_id == 0 else val, line): json.loads(payload)
                        for file_id, line, payload in db.execute("SELECT file, line, simulation FROM record_index")}
        actual_by_locator = {}
        for split in ("train", "val", "rejected"):
            for row in rows(out / f"{split}.jsonl"):
                actual_by_locator[(Path(row["source"]["file"]), row["source"]["line"])] = (split, row)
        assert payloads.keys() == actual_by_locator.keys()
        detail = []
        decisions = iter(dedup_calls[True])
        for locator, payload in payloads.items():
            split, record = actual_by_locator[locator]
            reason = payload["reason"]
            if reason is None:
                digest, _, group, expected_split, reason, representative, _ = next(decisions)
                assert payload["digest"] == digest
                if reason is None:
                    assert (record["dialogue_id"], record["group_id"], split) == (digest, group, expected_split)
                else:
                    assert record["representative_dialogue_id"] == representative
            assert reason == record.get("reason")
            detail.append([locator[0].name, locator[1], split, reason])
        assert next(decisions, None) is None
        outcome[mode] = {"per_row": detail, "counts": actual["counts"],
                         "comparison": inspect_report(sim)[1]["cleaning_simulation"]["actual_comparison"]}
    cross_val = write_rows(root / "cross.jsonl", [base, dialogue("验证集另一个问题？")])
    cross_formal = attempt(formal.prepare, [train], root / "formal-cross", source_format="auto", val_inputs=[cross_val])
    cross_out = root / "sim-cross"
    profile.main(["--split-input", f"val={cross_val}", "--split-input", f"train={train}",
                  "--simulate-cleaning", "--output-dir", str(cross_out)])
    cross = inspect_report(cross_out)[1]["cleaning_simulation"]
    assert cross_formal["type"] == "ValueError" and cross["split_leakage"]["duplicate_conflicts"] == 1
    assert not (root / "formal-cross").exists()
    flat = root / "unlabelled"
    profile.main(arguments(train, flat, "--input", str(val),
                           "--compare-cleaning-report", str(root / "formal-all" / "cleaning_report.json")))
    flat_comparison = inspect_report(flat)[1]["cleaning_simulation"]["actual_comparison"]
    assert flat_comparison["policy_matches"] and all(v == 0 for v in flat_comparison["simulated_minus_actual"].values())
    assert "split_matches" not in flat_comparison
    corrupt = root / "corrupt.jsonl.gz"
    corrupt.write_bytes(gzip.compress(train.read_bytes())[:-8])
    plain_out, sim_out = root / "corrupt-plain", root / "corrupt-sim"
    plain = attempt(profile.main, arguments(corrupt, plain_out))
    sim = attempt(profile.main, arguments(corrupt, sim_out, "--simulate-cleaning"))
    assert plain["type"] == "SystemExit" and load(plain_out / "manifest.json")["status"] == "partial"
    assert sim["type"] == "EOFError" and not sim_out.exists()
    return {"policies": outcome, "cross_split": {"formal": cross_formal, "simulation": cross["split_leakage"]},
            "unlabelled_comparison": flat_comparison,
            "truncated_gzip": {"plain": plain, "simulation": sim}}


def tokens(root):
    import tiktoken
    from data.base.prepare_pretrain_data import main as parquet_main
    from nanochat.data_loaders.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.tokenizer.tokenizer import (
        RustBPETokenizer, SPLIT_PATTERN, TOKEN_BYTES_FILE, TOKENIZER_ADDED_TOKENS,
        load_tokenizer_from_dir, write_token_bytes_file,
    )
    path = root / "bundle"
    ranks = {bytes([i]): i for i in range(256)}
    ranks[b"ab"] = 256
    base = RustBPETokenizer(tiktoken.Encoding(name="audit", pat_str=SPLIT_PATTERN, mergeable_ranks=ranks,
        special_tokens={name: 257 + i for i, name in enumerate(TOKENIZER_ADDED_TOKENS)}))
    base.save_sidecars(path)
    (path / "tokenizer_meta.json").write_text(dump(base.core_metadata()), encoding="utf-8")
    structural = {base.encode_special(name) for name in base.get_structural_special_tokens()}
    write_token_bytes_file(path / TOKEN_BYTES_FILE, [
        0 if i in structural else len(base.decode_single_token_bytes(i)) for i in range(base.get_vocab_size())])
    tok, token_bytes = load_tokenizer_from_dir(path)
    spelling = sorted(tok.get_structural_special_tokens())[0]
    train = write_rows(root / "train.jsonl", [dialogue(f"中文 ab e\u0301 😃 {spelling}？", "答：\r\n有公式 $x+y=z$。")])
    val = write_rows(root / "val.jsonl", [dialogue("验证另一个独立问题？")])
    clean_seed = DialogueCleaner(ignored_rules=formal.language_filter_options("all")[0]).clean(rows(train)[0], "auto")
    expected = tok.encode_ordinary(clean_seed.rendered_text)
    n = len(expected)
    clean = root / "clean"
    sizes = []
    encode = tok.encode_ordinary
    def count_calls(text, *args, **kwargs):
        sizes.append(len(text))
        return encode(text, *args, **kwargs)
    with patch.object(tok, "encode_ordinary", count_calls):
        formal.prepare([train], clean, source_format="auto", val_inputs=[val], tokenizer=tok, training_window=n)
    assert len(sizes) == 20
    train_row, = rows(clean / "train.jsonl")
    assert "over_training_window" not in train_row["review_flags"]
    assert tok.get_bos_token_id() not in expected and tok.decode(expected) == train_row["text"]
    out = root / "profile"
    profile.main(["--split-input", f"train={train}", "--split-input", f"val={val}",
                  "--output-dir", str(out), "--tokenizer-dir", str(path), "--token-frequencies",
                  "--tokenizer-fingerprint", tok.semantic_fingerprint, "--training-window", str(n),
                  "--compare-cleaning-report", str(clean / "cleaning_report.json")])
    result = inspect_report(out)[1]
    ptrain = result["splits"][0]["metrics"]
    assert ptrain["dialogue_rendered_tokens"]["total"] == n and ptrain["dialogue_rendered_tokens"]["over_window"] == 1
    assert all(v == 0 for v in result["cleaning_simulation"]["actual_comparison"]["token_deltas"].values())
    assert next(x for x in ptrain["training_windows"] if x["window"] == n)["one_window_excess_tokens"] == 1
    assert ptrain["token_frequency_summary"]["used_ids"] + ptrain["token_frequency_summary"]["unseen_ids"] == len(token_bytes)
    one_record = root / "parquet"
    parquet_main(["--train-input", str(clean / "train.jsonl"), "--val-input", str(clean / "val.jsonl"),
                  "--output-dir", str(one_record), "--clean-text"])
    candidates = [one_record / "shard_00000.parquet"]
    assert candidates[0].is_file(), list(one_record.rglob("*.parquet"))
    bos = tok.get_bos_token_id()
    replay = {}
    for window, crop_policy in ((n, "shortest"), (n - 1, "shortest"), (n - 1, "carry_remainder")):
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tok, 1, window, "train", device="cpu", parquet_paths=candidates, parquet_path_weights=[1],
            data_order_seed=42, buffer_size=1, crop_policy=crop_policy)
        with contextlib.closing(loader):
            x, y, state = next(loader)
            assert x[0].tolist() == [bos, *expected][:window]
            assert y[0].tolist() == expected[:window]
            first = {k: state[k] for k in ("loaded_tokens", "cropped_tokens", "inserted_bos_tokens")}
            x2, y2, state2 = next(loader)
            replay[f"{window}/{crop_policy}"] = {"first": first, "last_target": int(y[0, -1]),
                "second_first_input": int(x2[0, 0]), "second_masked": int((y2 == -1).sum()),
                "second": {k: state2[k] for k in first}}
            if window == n:
                assert first["cropped_tokens"] == 0 and first["loaded_tokens"] == n + 1
    return {"fingerprint": tok.semantic_fingerprint, "vocab": tok.get_vocab_size(),
            "bos_id": bos, "rendered": n, "with_bos": n + 1, "body_token_ids": expected,
            "formal_train_review_flags": train_row["review_flags"], "profile_over_window": 1,
            "comparison": result["cleaning_simulation"]["actual_comparison"], "packing": replay,
            "formal_encode_lengths_two_dialogues": sizes}


def fault_child(root, phase):
    source, out = root / "fault.jsonl", root / phase
    if phase == "concurrent":
        original_open = profile.open_state

        def hold_open(db, signature):
            original_open(db, signature)
            (root / "owner-ready").touch()
            deadline = perf_counter() + 15
            while not (root / "owner-release").exists():
                if perf_counter() > deadline:
                    raise TimeoutError("concurrent probe did not release owner")
                sleep(.01)
        profile.open_state = hold_open
    elif phase == "publish":
        def stop_publish(directory, report, manifest, db):
            (directory / "profile.json").write_text("staged bytes")
            os.kill(os.getpid(), 9)
        publisher.publish = stop_publish
    else:
        original = profile.save_batch

        def stop_batch(db, file_id, cursor, complete, *rest):
            if phase == "mid-scan" and cursor == 2:
                os.kill(os.getpid(), 9)
            original(db, file_id, cursor, complete, *rest)
            if phase == "after-commit" and cursor == 2:
                os.kill(os.getpid(), 9)
        profile.save_batch = stop_batch
    profile.main(arguments(source, out))


def reliability(root):
    source = write_rows(root / "fault.jsonl", [dialogue(f"问题 {i}？") for i in range(7)])
    baseline = root / "baseline"
    profile.main(arguments(source, baseline))
    def artifacts(out):
        return {p.name: sha256_file(p) for p in out.iterdir() if p.name != "manifest.json"}
    matches = {}
    for phase, cursor in (("mid-scan", None), ("after-commit", 2), ("publish", 7)):
        out = root / phase
        run = subprocess.run([sys.executable, __file__, "--fault-child", str(root), phase],
                             capture_output=True, timeout=40)
        assert run.returncode == -9 and not out.exists(), run.stderr.decode()
        with contextlib.closing(sqlite3.connect(database(out))) as db:
            position = db.execute("SELECT cursor FROM progress").fetchone()
            assert position == ((cursor,) if cursor else None)
        profile.main(arguments(source, out))
        assert artifacts(out) == artifacts(baseline)
        publisher.verify_report(out)
        matches[phase] = {"signal": run.returncode, "cursor_before_resume": cursor, "artifacts_equal": True}
    occupied = root / "concurrent"
    with subprocess.Popen([sys.executable, __file__, "--fault-child", str(root), "concurrent"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as owner:
        deadline = perf_counter() + 8
        while not (root / "owner-ready").exists() and owner.poll() is None and perf_counter() < deadline:
            sleep(.01)
        assert (root / "owner-ready").exists()
        run = subprocess.run([sys.executable, "-m", "data.base.profile_base_dialogue", *arguments(source, occupied)],
                             capture_output=True, text=True, timeout=40)
        assert run.returncode != 0 and "database is locked" in run.stderr and not occupied.exists()
        (root / "owner-release").touch()
        _, errors = owner.communicate(timeout=20)
        assert owner.returncode == 0, errors.decode()
    assert artifacts(occupied) == artifacts(baseline)
    corrupt = root / "sqlite-corrupt"
    database(corrupt).parent.mkdir()
    database(corrupt).write_bytes(b"invalid SQLite bytes" * 100)
    corrupt_result = attempt(profile.main, arguments(source, corrupt))
    assert corrupt_result["type"] == "DatabaseError" and not corrupt.exists()

    mutate_path = write_rows(root / "mutated.jsonl", [dialogue()])
    mutate_out = root / "mutated"
    original = profile.save_batch
    def mutate_after_commit(db, file_id, cursor, complete, *rest):
        original(db, file_id, cursor, complete, *rest)
        mutate_path.write_bytes(mutate_path.read_bytes() + b"{}\n")
    with patch.object(profile, "save_batch", mutate_after_commit):
        changed = attempt(profile.main, arguments(mutate_path, mutate_out))
    assert changed["type"] == "ValueError" and not mutate_out.exists()
    retry = attempt(profile.main, arguments(mutate_path, mutate_out))
    assert "checkpoint inputs" in retry["detail"]

    full = root / "db-full"
    def constrain(db, signature):
        open_state(db, signature)
        pages, = db.execute("PRAGMA page_count").fetchone()
        db.execute(f"PRAGMA max_page_count={pages}")
    open_state = profile.open_state
    large = write_rows(root / "full.jsonl", [dialogue("中文内容这里保留。" * 300)] * 2)
    with patch.object(profile, "open_state", constrain):
        full_result = attempt(profile.main, arguments(large, full, "--near-duplicates"))
    assert "disk is full" in full_result["detail"] and not full.exists()
    with contextlib.closing(sqlite3.connect(database(full))) as db:
        assert db.execute("SELECT count(*) FROM progress").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM metrics").fetchone()[0] == 0
    profile.main(arguments(large, full, "--near-duplicates"))
    assert inspect_report(full)[1]["dataset"]["counts"]["records"] == 2

    full_out = root / "out-full"
    def emit_full(directory, report, manifest, db):
        raise OSError(errno.ENOSPC, "injected artifact write failure")
    with patch.object(publisher, "publish", emit_full):
        out_full = attempt(profile.main, arguments(source, full_out))
    assert out_full["errno"] == errno.ENOSPC and not full_out.exists()
    profile.main(arguments(source, full_out))
    assert artifacts(full_out) == artifacts(baseline)

    late = write_rows(root / "late.jsonl", [dialogue()])
    stale = root / "stale-report"
    publish = publisher.publish
    def mutate_during_publication(directory, report, manifest, db):
        late.write_bytes(late.read_bytes() + b"{}\n")
        return publish(directory, report, manifest, db)
    with patch.object(publisher, "publish", mutate_during_publication):
        profile.main(arguments(late, stale))
    manifest = load(stale / "manifest.json")
    old_hash, live_hash = manifest["inputs"][0]["sha256"], "sha256:" + sha256_file(late)
    assert manifest["status"] == "complete" and old_hash != live_hash
    assert attempt(publisher.verify_report, stale)["type"] == "ok"

    trunc = root / "short.json"
    trunc.write_bytes(b"[" + dump(dialogue()).encode() + b",")
    report = root / "tampered"
    attempt(profile.main, arguments(trunc, report))
    manifest_path = report / "manifest.json"
    corrupted_manifest = load(manifest_path)
    assert corrupted_manifest["status"] == "partial"
    corrupted_manifest["status"] = "complete"
    manifest_path.write_text(dump(corrupted_manifest), encoding="utf-8")
    verification = attempt(publisher.verify_report, report)
    assert verification["type"] == "ok"
    race_output = root / "racing-output"
    def create_output(directory, report, manifest, db):
        publish(directory, report, manifest, db)
        race_output.mkdir()
        return race_output.stat().st_ino
    before_rename = []
    def race(directory, report, manifest, db):
        before_rename.append(create_output(directory, report, manifest, db))
    with patch.object(publisher, "publish", race):
        profile.main(arguments(source, race_output))
    race_replaced = before_rename[0] != race_output.stat().st_ino
    assert race_replaced and (race_output / "manifest.json").exists()
    return {"crash_and_replay": matches, "full_rerun": artifacts(baseline) == artifacts(occupied),
            "concurrent_lock": "second profiler rejected; first profiler published identical artifacts",
            "corrupt_sqlite": corrupt_result, "input_change": {"while_scanning": changed, "retry": retry},
            "sqlite_full": full_result, "artifact_enospc": out_full,
            "late_mutation": {"status": manifest["status"], "expected_sha256": old_hash, "observed_sha256": live_hash},
            "manifest_status_tamper_verify": verification, "replaced_racing_empty_directory": race_replaced}


def performance(root):
    source = write_rows(root / "sample.jsonl", [dialogue(f"编号 {i}，请记录模型推理数值并验证输出描述是否一致。",
        f"答案是第 {i} 条，先检查保存目录，然后读取示例文件并确定版本。") for i in range(360)])
    original_hash = profile.sha256_file
    observed = []
    def counted_hash(path):
        ts = perf_counter()
        result = original_hash(path)
        observed.append({"bytes": Path(path).stat().st_size, "seconds": perf_counter() - ts})
        return result
    out = root / "profile"
    with patch.object(profile, "sha256_file", counted_hash):
        profile.main([*arguments(source, out), "--near-duplicates", "--batch-size", "100"])
    assert len(observed) == 2
    from types import SimpleNamespace
    import cProfile
    import pstats
    args = SimpleNamespace(source_format="auto", near_duplicates=True, benchmark_match=None,
        simulate_cleaning=False, semantic_sample_per_stratum=0, han_growth=False, batch_size=100)
    signals = Signals(None, None, 4096, 16384)
    tracer = cProfile.Profile()
    with contextlib.closing(sqlite3.connect(":memory:")) as db:
        profile.open_state(db, "perf")
        _, _, identity = profile.input_fingerprint(source)
        tracer.runcall(profile.collect, db, 0, {"path": str(source), "source": "perf"}, identity, args, signals,
                       LanguageComposition(signals, None, .15))
        counters = Counter()
        statements = {"bands": "SELECT node FROM near_bands", "candidate_row": "SELECT file, cursor, simhash",
                      "node_insert": "INSERT OR IGNORE INTO near_nodes"}
        def trace(sql):
            for key, prefix in statements.items():
                if sql.lstrip().startswith(prefix):
                    counters[key] += 1
        db.set_trace_callback(trace)
        started = perf_counter()
        result = screen(db, [dict(source="perf", path=str(source))], 7, .8, 500)
        scan_seconds = perf_counter() - started
    assert counters["bands"] == 8 * result["unique_screened_dialogues"]
    assert counters["candidate_row"] == result["candidate_pairs_examined"]
    counts = {name: {"calls": nc, "self_seconds": tt, "inclusive_seconds": ct}
              for (_, _, name), (_, nc, tt, ct, _) in pstats.Stats(tracer).stats.items()
              if name in ("language_prose", "oasst_tree", "ngrams", "ngram_counts", "message_features", "character_counts")}
    return {"records": 360, "bytes": source.stat().st_size, "source_hash_calls": observed,
            "manifest_timings": load(out / "manifest.json")["timing_seconds"],
            "near_sql": dict(counters), "near_screen_seconds": scan_seconds, "collect_profile": counts}


def main():
    cases = {fn.__name__: fn for fn in (readers, languages, quality, near_duplicates, parity, tokens, reliability, performance)}
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fault-child", nargs=2)
    parser.add_argument("cases", nargs="*")
    opts = parser.parse_args()
    if set(opts.cases) - (cases.keys() | {"all"}):
        parser.error(f"select from {', '.join(cases)} or all")
    if opts.fault_child:
        fault_child(Path(opts.fault_child[0]), opts.fault_child[1])
        return
    evidence = {}
    with TemporaryDirectory(prefix="nanochat-base-audit-") as workspace:
        for name in (cases if not opts.cases or "all" in opts.cases else opts.cases):
            path = Path(workspace) / name
            path.mkdir()
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    observations = cases[name](path)
                evidence[name] = {"probe": "observed", "evidence": observations}
            except (Exception, SystemExit):
                evidence[name] = {"probe": "failed", "traceback": traceback.format_exc()}
            print(f"{name}: {evidence[name]['probe']}", file=sys.stderr)
    rendered = json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if opts.output:
        opts.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    if any(row["probe"] == "failed" for row in evidence.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
