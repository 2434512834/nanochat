import json

import pytest

from data.base import profile_base_dialogue
from data.base.corpus_language_audit import classifier, content_evidence
from data.base.dialogue_profile_quality import language_detector
from data.base.dialogue_profile_signals import Signals


def test_mixed_language_span_offsets():
    pytest.importorskip("langdetect")
    text = "今天使用 Python 处理数据，training speed 提升了。"
    category, _ = classifier()(text)
    assert category == "L04"
    _, spans = content_evidence(text, category, (), language_detector(None, 4))
    assert [(span["type"], text[span["start"]:span["end"]], span["code_points"]) for span in spans] == [
        ("chinese", "今天使用", 4), ("technical_term", "Python", 6), ("chinese", "处理数据", 4),
        ("english", "training speed", 14), ("chinese", "提升了", 3),
    ]


def test_corpus_language_classifies_examples():
    pytest.importorskip("langdetect")
    classify = classifier()
    samples = {
        "今天过得怎么样？": "L01", "今天過得怎麼樣？": "L02",
        "How are you today?": "L03", "今天过得怎么样？ How are you today?": "L04",
        "今日はいい天気です。": "L05", "오늘 날씨가 좋습니다.": "L06",
        "Bonjour": "L07", "123456789": "L08", "@#$%^&": "L09",
        'print("hello")': "L10", "E=mc²": "L11", "�▒乱码": "L12",
    }
    for text, expected in samples.items():
        assert classify(text)[0] == expected, text
    assert classify("今天 CUDA 运行正常吗？")[0] == "L01"
    assert classify("今天使用 CUDA 训练模型。")[0] == "L01"
    assert classify("今天用 CUDA 训练模型，the results look promising.")[0] == "L04"
    assert classify("这台GPU有24 GB显存吗？")[0] == "L01"
    assert classify("今天過得怎麼樣？ How are you today?")[0] == "L04"
    assert classify("日志显示：The connection timed out. 应如何排查？")[0] == "L04"
    assert classify("HOW ARE YOU TODAY?")[0] == "L03"
    assert classify("CUDA") == ("L12", "short_ambiguous")
    assert classify("-1,234.50%")[0] == "L08"
    assert classify("2026-12-06")[0] == "L08"
    assert classify("2026-02-30")[0] != "L08"
    assert classify("2+3")[0] == "L11"
    assert classify("今天过得怎么样？2")[0] == "L01"
    assert classify("请回答这个问题。한")[0] != "L06"
    assert classify("👩‍💻")[0] == "L09"
    assert classify("�")[1] == "damaged_encoding"
    assert classify(" ")[1] == "empty"
    assert classify("正常中文。�") == ("L12", "damaged_encoding")
    assert classify("这\u200b是中文") == ("L12", "unrecognized_control")
    assert classify("示例\n```python\nprint(1)\n```")[0] == "L10"
    assert classify("这段程序会输出数字。\n```python\nprint(1)\n```")[0] == "L01"
    assert classify("# 标题")[0] != "L10"


@pytest.mark.parametrize(("text", "code"), [
    ("Привет, как дела?", "ru"),
    ("Привет! Как дела?", "ru"),
    ("Olá, tudo bem?", "pt"),
    ("Ola\u0301, tudo bem?", "pt"),
])
def test_short_greetings_agree_in_corpus_and_profile(text, code):
    pytest.importorskip("langdetect")
    assert classifier()(text) == ("L07", code)
    detect = language_detector()
    assert detect(text) == (code, None)
    profile = Signals(None, None, 4096, 16384, detect_language=detect)
    measurements = profile.message_features(text)[8]
    assert measurements["message_detected_languages", code] == 1
    assert measurements["message_language_confidence_decile", "unscored"] == 1


def test_confirmed_classification_boundaries():
    pytest.importorskip("langdetect")
    classify = classifier()
    examples = {
        "Ｈｏｗ ａｒｅ ｙｏｕ ｔｏｄａｙ？": "L03",
        "今天的 model performance 很好。": "L04",
        "這個方案 works well，效果很好。": "L04",
        "请 check the logs。": "L04",
        "今日は CUDA を使います。": "L05",
        "あ": "L12",
        "東京都": "L12",
        "人工知能": "L12",
        "10:30": "L08",
        "10:30:59": "L08",
        "50%": "L08",
        "😊😂❤️": "L09",
        "1️⃣": "L09",
        "🇨🇳": "L09",
        "代码如下：\n```python\nx = 2\n```": "L10",
        'echo "hello"': "L10",
        "SELECT name FROM users WHERE id = 1;": "L10",
        "√(x²+y²)": "L11",
        r"\frac{a+b}{c}": "L11",
        "请计算 E=mc² 的结果。": "L01",
    }
    for body, expected in examples.items():
        assert classify(body)[0] == expected, body
    assert classify("24:00")[0] != "L08"
    assert classify("10:99")[0] != "L08"
    assert classify("x = 2") == ("L12", "code_math_ambiguity")
    assert classify("你好") == ("L12", "chinese_script_undetermined")
    assert classify("Please check the logs. Merci pour votre aide.") == ("L12", "unsupported_language_mix")
    assert classify("Please check the logs. Tell me what you see.")[0] == "L03"


def test_standalone_web_and_structured_contents():
    pytest.importorskip("langdetect")
    classify = classifier()
    assert classify("https://example.com/path?q=hello") == ("L12", "standalone_url")
    assert classify("请访问 https://example.com/docs 阅读接口说明。")[0] == "L01"
    assert classify('{"enabled": true, "count": 2}') == ("L10", "structured_json")
    assert classify("enabled: true\ncount: 2") == ("L10", "structured_yaml")
    assert classify("[[1,2],[3,4]]") == ("L11", "numeric_matrix")
    assert classify("[[true,2],[3,4]]") == ("L10", "structured_json")
    assert classify("[[1,2],[3]]") == ("L10", "structured_json")
    assert classify("```json\n[[1,2],[3,4]]\n```")[0] == "L10"
    assert classify('This text describes a JSON object: {"enabled": true}.')[0] == "L03"
    assert classify("Summary: This change improves reliability.\nDetails: It prevents repeated failures.")[0] == "L03"


def test_language_root_exports_classification_evidence(tmp_path):
    pytest.importorskip("langdetect")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    bodies = ["你好", "今天过得很开心😊", "😊😂❤️", "東京都", "今天 CUDA 运行正常吗？",
              "今天心情很好😊", "今天的能量公式是 E=mc²", "這是一段简体文字", "https://example.com/path"]
    (corpus / "sample.jsonl").write_text("".join(
        json.dumps({"messages": [{"role": "user", "content": body}]}) + "\n" for body in bodies
    ), encoding="utf-8")
    output = tmp_path / "report"
    review = tmp_path / "review.jsonl"
    profile_base_dialogue.main(["--language-root", str(corpus), "--output-dir", str(output),
                                "--language-review-rows", str(review)])
    rows = [json.loads(line) for line in review.read_text(encoding="utf-8").splitlines()]
    assert [row["text"] for row in rows] == bodies
    assert [(row["category"], row["detected_language"], row["chinese_script"]) for row in rows] == [
        ("L12", "zh", "unknown"), ("L01", "zh", "Hans"), ("L09", None, None), ("L12", None, None),
        ("L01", "zh", "Hans"), ("L12", "zh", "unknown"), ("L12", "zh", "unknown"), ("L12", "zh", "mixed"),
        ("L12", None, None),
    ]
    assert [row["auxiliary_tags"] for row in rows] == [
        [], ["contains_emoji"], ["contains_emoji"], [], ["contains_technical_term"],
        ["contains_emoji"], ["contains_math"], [], ["contains_url"],
    ]
    assert [row["evidence"] for row in rows[5:]] == [
        "chinese_script_undetermined", "chinese_script_undetermined", "zh_script_mixed", "standalone_url",
    ]
    report = json.loads((output / "corpus-language.json").read_text(encoding="utf-8"))
    assert report["files"][0]["counts"] == {"L01": 2, "L09": 1, "L12": 6}
    assert report["files"][0]["characters"] == {
        "L12": sum(len(bodies[i]) for i in (0, 3, 5, 6, 7, 8)),
        "L01": len(bodies[1]) + len(bodies[4]),
        "L09": len(bodies[2]),
    }


def test_language_audit_counts_raw_characters_and_traces_evidence(tmp_path):
    pytest.importorskip("langdetect")
    corpus = tmp_path / "corpus"
    bodies = {
        "a": ["我使用 CUDA 训练模型", "👍🏻🇨🇳👨‍👩‍👧", ""],
        "b": ['请解释 `print("hello")` 和公式 E=mc²。', "é e\u0301 © ©️"],
    }
    for source, texts in bodies.items():
        directory = corpus / source
        directory.mkdir(parents=True)
        (directory / "sample.jsonl").write_text("".join(
            json.dumps({"messages": [{"role": "user", "content": body}]}) + "\n" for body in texts
        ), encoding="utf-8")
    out = tmp_path / "out"
    review = tmp_path / "review.jsonl"
    profile_base_dialogue.main(["--language-root", str(corpus), "--output-dir", str(out),
                                "--language-review-rows", str(review)])
    rows = [json.loads(line) for line in review.read_text(encoding="utf-8").splitlines()]
    report = json.loads((out / "corpus-language.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in rows] == bodies["a"] + bodies["b"]
    assert len({row["message_id"] for row in rows}) == len(rows)
    overall = report["character_profile"]
    assert overall["totals"]["messages"] == len(rows) == sum(item["messages"] for item in overall["by_label"].values())
    assert overall["totals"]["code_points"] == sum(len(row["text"]) for row in rows)
    assert overall["totals"]["grapheme_clusters"] == sum(row["grapheme_clusters"] for row in rows)
    assert overall["totals"]["emoji_sequences"] == 4
    for source, group in report["source_character_profiles"].items():
        assert group["totals"]["code_points"] == sum(map(len, bodies[source]))
    for group in (overall, *report["source_character_profiles"].values()):
        for stats in (group["totals"], *group["by_label"].values()):
            assert sum(item["count"] for item in stats["composition"].values()) == stats["code_points"]

    zh = report["source_character_profiles"]["a"]["by_label"]["L01"]["composition"]
    assert zh["han"] == {"count": 7, "share_all": 7 / 13, "share_non_whitespace": 7 / 11}
    assert zh["whitespace"]["share_non_whitespace"] is None
    assert [(row["code_points"], row["grapheme_clusters"], row["emoji_sequences"], row["emoji_sequence_code_points"])
            for row in (rows[1], rows[2], rows[4])] == [(9, 3, 3, 9), (0, 0, 0, 0), (9, 7, 1, 2)]
    assert [(part["type"], rows[3]["text"][part["start"]:part["end"]]) for part in rows[3]["spans"]] == [
        ("chinese", "请解释"), ("code", '`print("hello")`'), ("chinese", "和公式"), ("math", "E=mc²"),
    ]
    assert [(part["type"], rows[0]["text"][part["start"]:part["end"]]) for part in rows[0]["spans"]] == [
        ("chinese", "我使用"), ("technical_term", "CUDA"), ("chinese", "训练模型"),
    ]
