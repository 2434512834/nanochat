import gzip
import hashlib
import io
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import pytest

from data.base import dialogue_profile_report, profile_base_dialogue as profiler
from data.base.dialogue_language_composition import ALGORITHM_VERSION, LANGUAGE_COLUMNS, LanguageComposition
from data.base.dialogue_profile_quality import language_detector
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
        "这是一段简体文字": "han_evidence",
        "這是一段繁體文字": "han_evidence",
        "這是一段简体文字": "han_evidence",
        "山": "han_evidence",
        "This is some text.": "latin_evidence",
        "请解释 Python 数据类型": "han_latin_mixed",
        "日本語の文": "han_evidence+kana_evidence",
        "한글 표현": "hangul_evidence",
        "Русский текст": "cyrillic_evidence",
        "12345": "digits_only",
        "！！": "symbols_only",
        " \t": "unknown",
    }
    for text, label in examples.items():
        assert signals.classify_script([text])[0] == label
    assert signals.classify_script(["这是一段简体文字"])[3] == "simplified"
    assert signals.classify_script(["這是一段繁體文字"])[3] == "traditional"
    assert signals.classify_script(["這是一段简体文字"])[3] == "mixed"
    assert signals.classify_script(["山"])[3] == "unknown"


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
        mixes = db.execute("""
            SELECT file, cursor, counts FROM dialogue_language_composition ORDER BY file, cursor
        """).fetchall()
    assert len(records) == 5
    assert records[0] == (0, 1, "sha256:" + hashlib.sha256(first_row).hexdigest())
    assert records[3][2] == records[0][2]
    assert [(file, cursor) for file, cursor, _ in mixes] == [(0, 1), (0, 3), (1, 1), (1, 2)]
    assert mixes[0][2] == mixes[2][2]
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


@pytest.fixture(scope="module")
def language_composition():
    pytest.importorskip("langdetect")
    signals = Signals(None, None, 4096, 16384)
    return LanguageComposition(signals, language_detector(), 0.15)


@pytest.mark.parametrize(("text", "labels", "codes"), [
    ("今天我们开始训练模型。", "simplified_chinese", ""),
    ("今天我們開始訓練模型。", "traditional_chinese", ""),
    ("這是一段简体文字。", "simplified_chinese traditional_chinese mixed_chinese_script", ""),
    ("山", "unknown_chinese_script", ""),
    ("请使用 Python 训练模型。", "simplified_chinese", ""),
    ("今天使用 CUDA 运行模型。", "simplified_chinese", ""),
    ("请使用 GPU 和 CUDA NVIDIA 进行训练。", "simplified_chinese", ""),
    ("How are you today?", "english", ""),
    ("Ｈｏｗ ａｒｅ ｙｏｕ ｔｏｄａｙ？", "english", ""),
    ("Please help me analyze this text.", "english", ""),
    ("今天的 model performance 很好。", "unknown_chinese_script english multilingual", ""),
    ("这个方案 works well，效果很好。", "simplified_chinese english multilingual", ""),
    ("這個方案 works well，效果很好。", "traditional_chinese english multilingual", ""),
    ("请确认 API response status。", "simplified_chinese english multilingual", ""),
    ('请运行 echo "hello" 输出问候语。', "simplified_chinese", ""),
    ('Run echo "hello" to print a greeting.', "english", ""),
    ('请用 print("Please explain this model") 输出结果。', "simplified_chinese", ""),
    ("请计算 √(x²+y²) 的结果。", "simplified_chinese", ""),
    ("E=mc² describes the relationship between mass and energy.", "english", ""),
    ("SELECT name FROM users; 请解释这段查询。", "simplified_chinese", ""),
    ("\\frac{a+b}{c} 可以这样简化。", "simplified_chinese", ""),
    ("Please explain this model.", "english", ""),
    ("The training process is complete.", "english", ""),
    ("今日はいい天気ですね。", "japanese", ""),
    ("ひらがなだけ", "japanese", ""),
    ("안녕하세요.", "korean", ""),
    ("안녕", "korean", ""),
    ("今天开始训练，请阅读 Please explain this model.", "simplified_chinese english multilingual", ""),
    ("今天开始训练。今日はいい天気ですね。", "simplified_chinese japanese multilingual", ""),
    ("今天开始训练, 안녕하세요.", "simplified_chinese korean multilingual", ""),
    ("今天开始训练。今日はいい天気です。오늘 날씨가 좋습니다.", "simplified_chinese japanese korean multilingual", ""),
    ("東京都", "unknown_chinese_script", ""),
    ("人工知能", "unknown_chinese_script", ""),
    ("学校生活", "unknown_chinese_script", ""),
    ("原発事故", "unknown_chinese_script", ""),
    ("苹果", "simplified_chinese", ""),
    ("别急", "simplified_chinese", ""),
    ("東京都。 Please explain this model.", "unknown_chinese_script english", ""),
    ("Please explain this model. Veuillez expliquer ce que fait ce modèle.", "english other_language multilingual", "fr"),
    ("今天开始训练。\n\nPlease explain this model.", "simplified_chinese english multilingual", ""),
    ("Please explain this model.\n\nОчень длинное предложение о хорошей погоде.", "english other_language multilingual", "ru"),
    ("Bonjour, je voudrais réserver une table. Очень длинное предложение о хорошей погоде.",
     "other_language multilingual", "fr ru"),
    ("Der Unterricht beginnt heute etwas später, weil der Lehrer krank ist.", "other_language", "de"),
    ("Me gustaría saber cuándo empieza la próxima clase.", "other_language", "es"),
    ("Gostaria de saber quando começa a próxima aula.", "other_language", "pt"),
    ("أريد أن أعرف متى يبدأ الدرس التالي في المدرسة.", "other_language", "ar"),
    ("Vorrei sapere quando comincia la prossima lezione.", "other_language", "it"),
    ("Привет, как дела?", "other_language", "ru"),
    ("Здраво, како си денес?", "other_language", "mk"),
    ("Olá, tudo bem?", "other_language", "pt"),
    ("Bonjour, comment allez-vous ?", "other_language", "fr"),
    ("Guten Morgen, wie geht es Ihnen?", "other_language", "de"),
    ("Hola, ¿cómo estás?", "other_language", "es"),
    ("Waxaan rabaa inaan barto af-Soomaali.", "other_language", "so"),
    ("Goeie môre, hoe gaan dit?", "other_language", "af"),
    ("De bibliotheek sluit vanavond om acht uur, dus we moeten onze boeken op tijd terugbrengen.",
     "other_language", "nl"),
    ("xqz", "unknown_language", ""),
    ("a", "unknown_language", ""),
    ("CUDA", "unknown_language", ""),
    ("GPU", "unknown_language", ""),
    ("OpenAI", "unknown_language", ""),
    ("CUDA OpenAI NVIDIA", "unknown_language", ""),
    ("John Smith", "unknown_language", ""),
    ("New York", "unknown_language", ""),
    ("Hello World!", "english", ""),
])
def test_language_composition_labels(language_composition, text, labels, codes):
    assert language_composition.message(text) == (set(labels.split()), set(codes.split()))


@pytest.mark.parametrize("case", [
    json.loads(line) for line in (Path(__file__).parent / "fixtures/base_language_composition_cases.jsonl")
    .read_text(encoding="utf-8").splitlines()
], ids=lambda case: case["id"])
def test_workbook_language_composition(language_composition, case):
    counts = language_composition.dialogue([{"role": "user", "content": case["text"]}])["user"]
    if not case["labels"]:
        assert not counts
        return
    expected = {"valid_messages", *case["labels"].split(), *(f"code:{code}" for code in case["codes"].split())}
    assert counts == dict.fromkeys(expected, 1)


@pytest.mark.parametrize("text", [
    "123456", "2026-12-09", "12:30:09", "-25", "3.14159", "https://example.com/a?value=5",
    "https://例子.测试/路径", "print('Hello world')", "def fn():\n    return 'hello world'",
    "for value in values:\n    print(value)", 'let x = "example";', '{"text": "Hello world"}',
    "SELECT id FROM users;", "SELECT *\nFROM users\nWHERE id = 1;", "$\\sqrt{x}$", "a + b = c",
    "α + β", "👩‍👩‍👧‍👧", "!!!", "\u0000\ufffd",
    'echo "hello"', 'echo "bonjour" && echo "hello"', 'printf "%s\\n" hello', "echo hello",
    'print("hello")', "def add(a, b): return a + b", "SELECT name FROM users WHERE id = 1;",
    "√(x²+y²)", "E=mc²", "1+2=3", "\\frac{a+b}{c}", "https://example.com/path",
    "α₁+β₂", "x² + y² = z²", "∑(x₁+x₂)",
])
def test_no_natural_language_without_detector(text):
    analyzer = LanguageComposition(Signals(None, None, 4096, 16384), None, 0.15)
    assert analyzer.message(text) == ({"no_natural_language"}, set())


def test_language_composition_share_applies_only_to_multilingual_flag(language_composition):
    text = "Please explain what this model does and why the training process was difficult. 안녕."
    assert language_composition.message(text)[0] == {"english", "korean"}
    signals = Signals(None, None, 4096, 16384)
    analyzer = LanguageComposition(signals, language_composition.detect, 0.02)
    assert analyzer.message(text)[0] == {"english", "korean", "multilingual"}


def test_unknown_fragments_count_towards_mixed_language_denominator(language_composition):
    text = "今天开始训练。 Please check the logs. QZXVQZXVQZXVQZXVQZXV."
    analyzer = LanguageComposition(Signals(None, None, 4096, 16384), language_composition.detect, 0.25)
    assert analyzer.message(text)[0] == {"simplified_chinese", "english"}


def test_composition_respects_minimum_letters_and_abstains_on_low_confidence():
    signals = Signals(None, None, 4096, 16384)
    detected = []

    def detect(text):
        detected.append(text)
        return "unknown", .57

    analyzer = LanguageComposition(signals, detect, .15, minimum_letters=12)
    assert analyzer.message("works well")[0] == {"unknown_language"}
    assert not detected
    assert analyzer.message("Blorfish grunkle")[0] == {"unknown_language"}
    assert detected == ["Blorfish grunkle"]


def test_language_composition_reports_share_message_denominators(tmp_path, monkeypatch):
    import socket
    from openpyxl import load_workbook

    pytest.importorskip("langdetect")

    def offline(*args, **kwargs):
        pytest.fail("BASE language composition attempted network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)

    def write(path, dialogues):
        path.write_text("".join(json.dumps({"messages": messages}) + "\n" for messages in dialogues),
                        encoding="utf-8")
        return path

    def messages(*items):
        return [{"role": role, "content": body} for role, body in items]

    train = write(tmp_path / "train.jsonl", [
        messages(("system", "Veuillez expliquer ce que fait ce modèle."),
                 ("user", "今天开始训练。 Please explain this model."),
                 ("assistant", "這是一段简体文字。"), ("user", "😂"),
                 ("assistant", "xqz"), ("tool", "Please explain this model."),
                 ("user", 123), ("assistant", "  "), ("user", "")),
        messages(("user", " "), ("assistant", None)),
    ])
    validation = write(tmp_path / "validation.jsonl", [
        messages(("user", "Please explain this model. Veuillez expliquer ce que fait ce modèle."),
                 ("assistant", "山")),
    ])
    inputs = ["--split-input", f"train={train}", "--split-input", f"validation={validation}"]
    original = [sha256_file(path) for path in (train, validation)]
    out = tmp_path / "enabled"
    profiler.main([*inputs, "--output-dir", str(out), "--language-id"])
    profiler.main(["--verify", str(out)])
    assert [sha256_file(path) for path in (train, validation)] == original
    report = json.loads((out / "profile.json").read_text())
    settings = report["language_composition_settings"]
    assert (settings["detector"], settings["detector_seed"], settings["minimum_confidence"],
            settings["minimum_letters"], settings["minimum_language_share"]) == ("langdetect", 0, 0.8, 8, 0.15)
    assert settings["detector_version"]
    assert (settings["algorithm_version"], settings["unicode_normalization"]) == (ALGORITHM_VERSION, "NFKC")
    mix = report["dataset"]["language_composition"]
    assert mix["valid_messages"] == 6
    for label, count in {"simplified_chinese": 2, "traditional_chinese": 1, "mixed_chinese_script": 1,
                         "unknown_chinese_script": 1, "english": 2, "other_language": 1, "multilingual": 2,
                         "unknown_language": 1, "no_natural_language": 1}.items():
        assert mix[f"{label}_count"] == count
        assert mix[f"{label}_ratio"] == count / 6
    assert [mix["by_role"][role]["valid_messages"] for role in ("user", "assistant", "system")] == [3, 3, 1]
    assert mix["by_role"]["system"]["other_language_codes"]["fr"]["ratio"] == 1
    assert mix["other_language_codes"]["fr"]["count"] == 1
    assert mix["other_language_codes"]["fr"]["ratio"] == 1 / 6
    sources = {item["source"]: item for item in report["sources"]}
    splits = {item["split"]: item["metrics"]["language_composition"] for item in report["splits"]}
    assert splits["train"]["valid_messages"] == 4
    assert splits["validation"]["valid_messages"] == 2
    for split, path in (("train", train), ("validation", validation)):
        source = sources[str(path)]
        assert splits[split] == source["metrics"]["language_composition"] == (
            source["files"][0]["metrics"]["language_composition"]
        )

    def sheet_rows(book, name):
        headings, *rows = book[name].values
        return [dict(zip(headings, row, strict=True)) for row in rows]

    book = load_workbook(out / "language_distribution.xlsx", read_only=True)
    try:
        rows = sheet_rows(book, "Dialogue Language Mix")
        assert len(rows) == 3 and {row["split"] for row in rows} == {"train", "validation"}
        first, empty, _ = sorted(rows, key=lambda row: (row["split"], row["line"]))
        assert first["raw_sha256"].startswith("sha256:")
        assert first["dialogue_script"] == "han_latin_mixed"
        assert (first["total_messages"], first["user_messages"], first["assistant_messages"]) == (9, 4, 3)
        assert (first["valid_messages"], first["english_ratio"], first["simplified_chinese_ratio"]) == (4, .25, .5)
        assert empty["valid_messages"] == 0
        assert all(empty[key] is None for key in LANGUAGE_COLUMNS if key.endswith("_ratio"))
        summary = sheet_rows(book, "Language Mix Summary")
        assert {row["scope"] for row in summary} == {"dataset", "source", "split", "file"}
        for key in LANGUAGE_COLUMNS:
            assert summary[0][key] == pytest.approx(mix[key])
        roles = sheet_rows(book, "Language Mix by Role")
        assert next(row for row in roles if row["scope"] == "dataset" and row["role"] == "system")[
            "other_language_ratio"] == 1
        assert sheet_rows(book, "Other Language Codes")[0]["language_code"] == "fr"
    finally:
        book.close()

    disabled = tmp_path / "disabled"
    profiler.main([*inputs, "--output-dir", str(disabled)])
    disabled_report = json.loads((disabled / "profile.json").read_text())
    assert not disabled_report["language_composition_settings"]["language_id_enabled"]
    disabled_mix = disabled_report["dataset"]["language_composition"]
    for label in ("english", "other_language", "multilingual", "unknown_language"):
        assert disabled_mix[f"{label}_count"] is disabled_mix[f"{label}_ratio"] is None
    assert disabled_mix["other_language_codes"] is None
    assert disabled_mix["simplified_chinese_count"] == 2
    assert disabled_mix["no_natural_language_count"] == 1


def test_legacy_checkpoint_forces_new_output_directory(tmp_path):
    original = tmp_path / "records.jsonl"
    original.write_text('{"messages": []}\n', encoding="utf-8")
    out = tmp_path / "legacy"
    state = tmp_path / ".legacy.checkpoint"
    state.mkdir()
    with sqlite3.connect(state / "state.sqlite") as db:
        db.execute("CREATE TABLE identity (id INTEGER PRIMARY KEY, signature TEXT)")
        db.execute("INSERT INTO identity VALUES (1, 'legacy-v10-signature')")
    with pytest.raises(ValueError, match="choose a new --output-dir"):
        profiler.main(["--input", str(original), "--output-dir", str(out)])
    with sqlite3.connect(state / "state.sqlite") as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [("identity",)]
    assert not out.exists()


def test_language_workbook_rolls_over_without_losing_rows(tmp_path, monkeypatch):
    from openpyxl import load_workbook

    monkeypatch.setattr(dialogue_profile_report, "EXCEL_MAX_ROWS", 4)
    path = tmp_path / "language.xlsx"
    name = "Dialogue Language Mix"
    dialogue_profile_report.workbook(path, [(name, ("line",), ((line,) for line in range(1, 9)))])
    book = load_workbook(path, read_only=True)
    try:
        assert book.sheetnames == [name, f"{name}_2", f"{name}_3"]
        assert [row[0] for sheet in book for row in list(sheet.values)[1:]] == list(range(1, 9))
    finally:
        book.close()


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
    assert metrics["message_script_distribution"]["latin_evidence"]["tokens"] == 1
    assert metrics["language_identification"]["status"] == "disabled"
    assert "message_detected_languages" not in metrics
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

    source_metadata = tmp_path / "source-metadata.json"
    source_metadata.write_text(json.dumps({
        "test/dialogues": {"license": "test-license", "split_records": {"train": 2}},
    }), encoding="utf-8")
    declared = tmp_path / "declared"
    with pytest.raises(SystemExit):
        profiler.main(["--download-report", str(check_path), "--download-root", str(root),
                       "--split", "train=train-*.jsonl", "--source-metadata", str(source_metadata),
                       "--output-dir", str(declared)])
    source_report = json.loads((declared / "profile.json").read_bytes())
    assert source_report["sources"][0]["upstream_metadata"]["license"] == "test-license"
    assert source_report["splits"][0]["record_coverage_ratio"] == 0.5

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


def test_cuda_script_evidence_does_not_imply_an_english_prediction():
    from collections import Counter

    content = "今天使用 CUDA 训练模型。"
    messages = [{"role": "user", "content": content}]
    for detector in (None, lambda text: ("zh-cn", 0.99)):
        metrics = Counter()
        Signals(None, None, 4096, 16384, detect_language=detector).inspect(
            messages, metrics, lambda *args: None,
        )
        assert metrics["message_script", "han_latin_mixed"] == 1
        assert metrics["message_primary_script", "han_evidence"] == 1
        assert metrics["message_auxiliary_script", "latin_evidence"] == 1
        assert metrics["message_detected_languages", "en"] == 0
        assert metrics["message_detected_languages", "zh-cn"] == int(detector is not None)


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

    val = tmp_path / "validation.jsonl"
    val.write_text(json.dumps(["现在去哪里？", "去图书馆。", "什么时候回来？", "晚上回来。"]), encoding="utf-8")
    expected = prepare([source], tmp_path / "production", source_format="auto", val_inputs=[val], seed=0)["counts"]
    simulation = profile["cleaning_simulation"]
    assert simulation["counts"] == {"input": 5, "retained": 2, "rejected": 3}
    assert simulation["counts"]["retained"] == expected["train"]
    assert {reason: row["records"] for reason, row in simulation["first_rejection"].items()} == {
        key: count for key, count in expected.items() if key not in ("input", "train", "val")
    }
    assert simulation["retained_rendered_tokens"] is None
    assert simulation["profile_signal_combinations"]["marketing_phrase + private_use"] == 1
    profiler.main(["--verify", str(output)])


def test_near_duplicate_screening_and_ngram_accounting(tmp_path):
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    original = [
        "请说明怎样安排周末阅读计划，并给出适合初学者的建议。",
        "可先选择感兴趣的主题，再每天安排二十分钟。读完后记录摘要和疑问。",
        "如果周六没有时间，怎么安排剩下的内容？",
        "可以把任务分成三个小部分，在周日上午依次完成。",
    ]
    changed = [message.replace("二十分钟", "三十分钟") for message in original]
    second_variant = [message.replace("二十分钟", "四十分钟") for message in original]
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    write_rows(first, [original, original, ["aaaaa"]])
    write_rows(second, [changed, second_variant, ["如何烹饪蔬菜？", "用蒸锅烹饪可以保留食材原有的风味。"]])
    hashes = [sha256_file(path) for path in (first, second)]
    out = tmp_path / "profile"
    profiler.main(args_for(first, second, out, "--near-duplicates"))
    report = json.loads((out / "profile.json").read_bytes())
    near = report["duplication"]["near"]
    assert near["status"] == "screened"
    assert near["eligible_records"] == 5
    assert near["unique_screened_dialogues"] == 4
    assert near["confirmed_pairs"] >= 2
    assert near["matched_dialogues"] == 3
    assert near["examples"][0]["a"]["line"] == 1
    assert near["examples"][0]["b"]["raw_sha256"].startswith("sha256:")
    assert report["duplication"]["exact"]["duplicate_occurrences"] == 1
    ngrams = report["sources"][0]["metrics"]["ngram_repetition"]["character_ngram_3"]
    assert ngrams["repeated_positions"] >= 2
    assert ngrams["repeated_position_ratio"] == ngrams["repeated_positions"] / ngrams["positions"]
    assert [sha256_file(path) for path in (first, second)] == hashes
    profiler.main(["--verify", str(out)])

    limited = tmp_path / "limited"
    profiler.main(args_for(first, second, limited, "--near-duplicates", "--near-candidate-limit", "1"))
    limited_near = json.loads((limited / "profile.json").read_bytes())["duplication"]["near"]
    assert limited_near["status"] == "candidate_limit_reached"
    assert limited_near["candidate_lists_truncated"] >= 1


def test_semantic_sample_reproducibility_and_verdict_acceptance(tmp_path):
    from data.base import semantic_dialogue_audit as audit

    source = tmp_path / "raw.jsonl"
    source.write_text("".join(json.dumps(["如何核对结果？", f"请先查看原始报告，样本编号为 {index}。"])
                              + "\n" for index in range(5)), encoding="utf-8")
    original = sha256_file(source)
    outputs = [tmp_path / "first", tmp_path / "second"]
    for directory in outputs:
        profiler.main(["--input", str(source), "--output-dir", str(directory),
                       "--semantic-sample-per-stratum", "2", "--semantic-sample-seed", "42"])
        profiler.main(["--verify", str(directory)])
    sample_path = outputs[0] / audit.SAMPLE_FILENAME
    assert sample_path.read_bytes() == (outputs[1] / audit.SAMPLE_FILENAME).read_bytes()
    assert sha256_file(source) == original
    sample = json.loads(sample_path.read_bytes())
    assert sample["strata"][0]["population"] == 5
    assert len(sample["samples"]) == 2
    assert "原始报告" not in sample_path.read_text(encoding="utf-8")

    def verdicts(path, coherence, fingerprint=None, rows=None):
        assessments = [
            {"sample_id": item["sample_id"], "sample_fingerprint": fingerprint or sample["report_fingerprint"],
             "checks": {"coherence": coherence, "relevance": "pass", "entity_consistency": "uncertain"}}
            for item in (sample["samples"] if rows is None else rows)
        ]
        path.write_text("".join(json.dumps(item) + "\n" for item in assessments), encoding="utf-8")

    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    verdicts(first, "pass")
    verdicts(second, "flag")
    args = ["--sample", str(sample_path), "--verdicts", f"a={first}", "--verdicts", f"b={second}",
            "--min-reviews", "2"]
    bad_agreement = tmp_path / "bad-agreement.json"
    with pytest.raises(SystemExit) as exc:
        audit.main([*args, "--min-agreement", "0.8", "--output", str(bad_agreement)])
    assert exc.value.code == 1
    scored = json.loads(bad_agreement.read_bytes())
    assert scored["status"] == "insufficient_agreement"
    assert scored["checks"]["coherence"]["disagreement"] == 2
    assert scored["reviewer_agreement"][0]["checks"]["coherence"]["cohen_kappa"] == 0
    assert scored["review_backlog"][0]["checks"]["coherence"] == "disagreement"
    verdicts(second, "pass")
    gold = tmp_path / "gold.jsonl"
    verdicts(gold, "pass")
    ratings = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
    for rating in ratings:
        rating["scores"] = {"coherence": 4}
    first.write_text("".join(json.dumps(row) + "\n" for row in ratings), encoding="utf-8")
    accepted = tmp_path / "accepted.json"
    audit.main([*args, "--gold", str(gold), "--min-agreement", "0.8", "--output", str(accepted)])
    score = json.loads(accepted.read_bytes())
    assert score["reviewers"]["a"]["numeric_score_summary"]["coherence"]["mean"] == 4
    assert score["human_gold"]["reviews"]["a"]["coherence"]["macro_f1"] == 1
    verdicts(second, "pass", rows=sample["samples"][:1])
    incomplete = tmp_path / "missing.json"
    with pytest.raises(SystemExit):
        audit.main([*args, "--output", str(incomplete)])
    assert json.loads(incomplete.read_bytes())["checks"]["relevance"]["coverage"] == 0.5

    verdicts(second, "pass", fingerprint="sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="different sample"):
        audit.main([*args, "--output", str(tmp_path / "invalid.json")])
    verdicts(second, "pass", rows=sample["samples"][:1] * 2)
    with pytest.raises(ValueError, match="duplicate sample_id"):
        audit.main([*args, "--output", str(tmp_path / "duplicates.json")])


def test_typed_parquet_and_real_format_adapters_report_overlap(tmp_path):
    from datetime import datetime, timezone
    from decimal import Decimal

    import pyarrow as pa
    import pyarrow.parquet as pq

    train = tmp_path / "train.parquet"
    validation = tmp_path / "validation.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    lexicon = tmp_path / "lexicon.tsv"
    lexicon.write_text("测试\tword\n上下文\ttechnical\n", encoding="utf-8")
    messages = [{"role": "user", "content": "请测试这些上下文。"},
                {"role": "assistant", "content": "好的，今天会测试。"}]
    pq.write_table(pa.Table.from_pylist([{
        "conversation_hash": "upstream-hash", "conversation": messages,
        "timestamp": datetime(2025, 1, 1, tzinfo=timezone.utc), "binary": b"\x00\xff", "score": Decimal("1.50"),
    }]), train)
    root = {"role": "prompter", "text": messages[0]["content"], "replies": [
        {"role": "assistant", "text": "Another answer", "rank": 1, "replies": []},
        {"role": "assistant", "text": messages[1]["content"], "rank": 0, "replies": []},
    ]}
    validation.write_text(json.dumps({"message_tree_id": "tree1", "prompt": root}) + "\n", encoding="utf-8")
    benchmark.write_text(json.dumps({"id": "q", "text": messages[0]["content"]}) + "\n", encoding="utf-8")
    output = tmp_path / "profile"
    profiler.main(["--split-input", f"train={train}", "--split-input", f"validation={validation}",
                   "--benchmark-jsonl", str(benchmark), "--chinese-lexicon", str(lexicon),
                   "--han-growth", "--output-dir", str(output)])
    report = json.loads((output / "profile.json").read_bytes())
    assert report["dataset"]["counts"]["dialogues"] == 2
    assert report["dataset"]["oasst_tree"] == {"trees": 1, "nodes": 3, "leaves": 2, "omitted_nodes": 1}
    assert report["dataset"]["benchmark_match_counts"]["raw_exact"] == 2
    assert {row["level"]: row["shared_keys"] for row in report["duplication"]["cross_split"]}["normalized"] == 1
    assert report["dataset"]["lexicon_word_frequency"] == {"上下文": 2, "测试": 4}
    assert report["han_coverage_growth"][-1]["dialogues"] == 2


def test_custom_simulation_policy_and_comparison(tmp_path):
    from data.base.prepare_base_dialogue import prepare

    source = tmp_path / "raw.jsonl"
    accepted = ["可以给一个例子吗？", "可以。", "再给一个呢？", "再给你一个例子。"]
    rows = [accepted, accepted, ["請閱讀。”", "好的"]]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    cleaned = tmp_path / "actual"
    val = tmp_path / "validation.jsonl"
    val.write_text(json.dumps(["现在去哪里？", "去图书馆。", "什么时候回来？", "晚上回来。"]), encoding="utf-8")
    prepare([source], cleaned, source_format="auto", val_inputs=[val], seed=42)
    default = tmp_path / "comparison"
    profiler.main(["--input", str(source), "--input", str(val), "--compare-cleaning-report", str(cleaned / "cleaning_report.json"),
                   "--output-dir", str(default)])
    baseline = json.loads((default / "profile.json").read_bytes())["cleaning_simulation"]
    assert baseline["actual_comparison"]["policy_matches"] is True
    assert baseline["actual_comparison"]["simulated_minus_actual"] == {"input": 0, "retained": 0, "rejected": 0}
    assert any("incomplete_multi_turn" in group and "traditional_or_mixed_chinese" in group
               for group in baseline["evaluable_rule_overlaps"])

    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"ignore_text_rules": ["traditional_or_mixed_chinese"],
                                  "min_complete_turns": 1, "exact_dedup": False, "normalized_dedup": False}),
                      encoding="utf-8")
    custom = tmp_path / "custom"
    profiler.main(["--input", str(source), "--simulation-policy", str(policy), "--output-dir", str(custom)])
    simulation = json.loads((custom / "profile.json").read_bytes())["cleaning_simulation"]
    assert simulation["counts"] == {"input": 3, "retained": 3, "rejected": 0}


def test_offline_classification_metrics_and_language_threshold(tmp_path):
    pytest.importorskip("langdetect")
    from data.base.dialogue_language_evaluation import classification_metrics, language_evaluation

    metrics = classification_metrics([("en", "en"), ("en", "unknown"), ("zh-cn", "zh-cn")])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["per_label"]["en"]["f1"] == pytest.approx(2 / 3)
    assert metrics["confusion_matrix"]["en"]["unknown"] == 1
    gold = tmp_path / "labels.jsonl"
    gold.write_text('{"text":"CUDA","language":"unknown"}\n'
                    '{"text":"Here is a longer English sentence to check this language detector.","language":"en"}\n',
                    encoding="utf-8")
    report = language_evaluation(gold, 0.8, 8)
    assert report["accuracy"] == 1
    assert report["unknown_ratio"] == 0.5


def test_packing_measurement_counts_masked_targets():
    from data.base.measure_dialogue_packing import measure

    class Labels:
        def numel(self):
            return 4

        def __eq__(self, value):
            assert value == -1
            return self

        def sum(self):
            return self

        def item(self):
            return 1

    state = {"loaded_tokens": 11, "cropped_tokens": 2, "inserted_bos_tokens": 1}
    report = measure(iter([(None, Labels(), state)] * 2), 2)
    assert report["effective_targets"] == 6
    assert report["effective_target_ratio"] == 0.75
    assert report["cropped_to_loaded_ratio"] == pytest.approx(2 / 11)
