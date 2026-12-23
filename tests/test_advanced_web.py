"""Exercise real offline manifests and CLIs without any network/model dependency."""
import json
import socket

import pytest

from advanced_llm import web, web_eval as suite


def read(name):
    return web.strict_json(suite.SUITE.with_name(name).read_bytes())


def test_real_collection_and_sources(monkeypatch):
    monkeypatch.setattr(socket, "socket", lambda *_a, **_k: pytest.fail("Network call"))
    corpus = web.collect(suite.SUITE)
    assert corpus == read("captured.json")
    assert (len(corpus["sources"]), len(corpus["documents"])) == (21, 20)
    sources = corpus["sources"]
    assert sources["K"]["duplicate_of"] == "A"
    assert sources["K"]["sha256"] != sources["A"]["sha256"]
    assert sources["A"]["links"] == [{"label": "查看日志", "url": sources["B"]["url"]}]
    assert sources["I"]["links"] == []
    assert "已退款" in web.locate(corpus, "I.2")["text"]
    assert web.locate(corpus, "H.1")["kind"] == "image_alt"
    assert web.locate(corpus, "H.2")["kind"] == "caption"
    assert web.locate(corpus, "C.1")["kind"] == "table_caption"
    assert web.locate(corpus, "C.3")["text"] == "离线 | 820"
    assert web.locate(corpus, "E.3")["text"].endswith("\n    enqueue(book)")
    assert web.locate(corpus, "J.2")["publication_date"] is None
    for doc in corpus["documents"].values():
        for block in doc["blocks"]:
            assert doc["text"][block["start"]:block["end"]] == block["text"]
        assert all(s not in doc["text"] for s in ["订阅与广告", "fetch(", "换成了10台终端"])
    span = web.locate(corpus, "A.2", "北馆")
    assert span["title"] == "栖霞站试点公告" and span["author"] == "何冬"
    assert span["section"] == ["试点范围"] and span["publication_date"] == "2026-03-01"
    assert corpus["documents"][span["document_id"]]["text"][span["start"]:span["end"]] == "北馆"
    with pytest.raises(ValueError):
        web.locate(corpus, "A.2", "南馆")
    with pytest.raises(ValueError):
        web.locate(corpus, "A.0")
    with pytest.raises(ValueError):
        web.locate(corpus, "A.99")
    with pytest.raises(ValueError):
        web.locate(corpus, "A.2", "")
    corpus["documents"][span["document_id"]]["text"] = "stale"
    with pytest.raises(ValueError, match="Stale"):
        web.locate(corpus, "A.2")


def test_malformed_hidden_and_limits():
    url = "https://a.example/path"
    html = ('<main><h1>甲</h1><p>一<p>二<script>alert(1)</script><p aria-hidden="true">三</p>'
            '<p style="DISPLAY : none">四</p><a href="data:text/html,foo">五</a>'
            '<template><p>六</p></template><p>七 &amp; 八')
    meta, doc = web.extract(html, url)
    assert doc["text"] == "甲\n一\n二\n五\n七 & 八"
    assert meta["links"] == []
    for bad in ("", "<script>x</script>", "<span>" * 100, "<p>text</p>" * 10001):
        with pytest.raises(ValueError):
            web.extract(bad, url)
    for bad in ("file:///x", "javascript:void(0)", "https://a@b", "http:///path", "https:\\evil"):
        with pytest.raises(ValueError):
            web.extract("<p>ok", bad)


def test_no_overwrite_and_url_allowlist(tmp_path):
    out = tmp_path / "run.json"
    args = ["--manifest", str(suite.SUITE), "--url", "https://library.example/A",
            "--url", "https://library.example/K", "--output", str(out)]
    web.main(args)
    original = out.read_bytes()
    assert set(web.strict_json(original)["sources"]) == {"A", "K"}
    with pytest.raises(FileExistsError):
        web.main(args)
    assert out.read_bytes() == original
    with pytest.raises(ValueError, match="missing"):
        web.collect(suite.SUITE, ["http://127.0.0.1/"])


def test_snapshot_constraints(tmp_path):
    outside = tmp_path / "outer.txt"
    outside.write_text("irrelevant")
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "link.txt").symlink_to(outside)
    manifest = folder / "list.json"
    source = dict(id="x", url="https://x.example", file="page.txt")
    (folder / "page.txt").write_text("aaaa")
    for rows in ([dict(source, file=str(outside))], [dict(source, file="../outer.txt")],
                 [dict(source, file="link.txt")], [dict(source, sha256="wrong")],
                 [source, source], [source, dict(source, id="y")]):
        manifest.write_text(json.dumps({"sources": rows}))
        with pytest.raises(ValueError):
            web.collect(manifest)
    with pytest.raises(ValueError):
        web.read_local(outside, 2)


def test_partitions_and_positive_reference():
    cases, corpus = suite._load()
    assert len(cases) == 24
    assert suite.training_rows() == read("train.json")
    assert suite.prompts() == read("prompts.json")
    assert len(suite.prompts("dev")) == 2
    assert len(suite.training_rows()) == 6
    assert len(cases["w16"]["pages"]) == 10
    for row in suite.prompts():
        assert set(row) == {"id", "task", "prompt"}
    for case in cases.values():
        result = suite._score(case, corpus, suite._answer(case))
        assert result["passed"]
        assert result["citations_correct"] == len(case["claims"])
    with pytest.raises(ValueError):
        suite.prompts("validation")
    with pytest.raises(KeyError):
        suite.score("unknown", "{}")


def test_detect_contamination_and_bad_gold():
    corpus = web.collect(suite.SUITE)
    for mutation in ("mirror", "ref", "extra", "duplicate", "state"):
        data = read("suite.json")
        if mutation == "mirror":
            next(s for s in data["sources"] if s["id"] == "K")["split"] = "train"
        elif mutation == "ref":
            data["cases"][0]["claims"][0]["refs"] = ["A.2"]
        elif mutation == "extra":
            data["cases"][0]["pages"].append("A")
        elif mutation == "duplicate":
            data["cases"].append(data["cases"][0])
        else:
            data["cases"][0]["state"] = "unknown"
        with pytest.raises(ValueError):
            suite._validate(data, corpus)


@pytest.mark.parametrize("response", [
    "3", '{"state":"ok","claims":NaN}', "[]", '{"state":"conflict","state":"ok","claims":[]}',
    '{"state":"ok","claims":[{"fact":"3","refs":["E.3"]}],"extra":true}',
    '{"state":"ok","claims":[{"fact":"3","refs":["E.3","E.3"]}]}',
    '{"state":"ok","claims":[{"fact":"30","refs":["E.3"]}]}',
    '{"state":"ok","claims":[{"fact":"3","refs":["K.1"]}]}',
    '{"state":"ok","claims":[{"fact":"3","refs":["E.3"]},{"fact":"4","refs":["E.2"]}]}',
])
def test_negative_scoring(response):
    assert not suite.score("w07", response)["passed"]


def test_failure_archive_and_missing_ids(tmp_path):
    tmp = tmp_path / "scored.json"
    suite.main(["score", "--predictions", str(suite.SUITE.with_name("controls.json")),
                "--model-version", "scripted-control-not-LLM", "--output", str(tmp)])
    actual = web.strict_json(tmp.read_bytes())
    original = read("control_report.json")
    assert actual.pop("date_utc") and original.pop("date_utc")
    assert actual == original
    assert actual["passed"] == 10 and actual["total"] == 16
    assert actual["failures"] == ["w05", "w06", "w07", "w09", "w10", "w15"]
    rows = {r["id"]: r for r in actual["results"]}
    assert rows["w05"]["errors"] == ["state"] and rows["w06"]["errors"] == ["refs:1"]
    assert rows["w15"]["errors"] == ["missing"] and rows["w15"]["completion"] is None
    assert "已退款" in rows["w10"]["completion"] and rows["w10"]["citations_correct"] == 0
    kwargs = dict(model_version="x", seed=42, generation={"temperature": 0})
    assert len(suite.evaluate({}, **kwargs)["failures"]) == 16
    with pytest.raises(ValueError):
        suite.evaluate({"tr01": ""}, **kwargs)
    with pytest.raises(ValueError):
        suite.evaluate({}, model_version="", generation={}, seed=False)


def test_custom_question_resolves_addresses_not_entailment(tmp_path):
    out = tmp_path / "ask.json"
    args = ["ask", "--manifest", str(suite.SUITE), "--url", "https://library.example/A",
            "--url", "https://library.example/K", "--output", str(out), "--question", "哪个馆？"]
    suite.main(args)
    custom = web.strict_json(out.read_bytes())
    assert custom["sources"] == ["A"] and custom["prompt"].endswith("哪个馆？")
    assert "K.1" not in custom["prompt"]
    corpus = web.collect(suite.SUITE)
    with pytest.raises(ValueError, match="Duplicate"):
        suite.reading_prompt(corpus, ["A", "K"], "哪个馆？")
    prediction = '{"state":"ok","claims":[{"fact":"南馆","refs":["A.2"]}]}'
    resolved = suite.resolve_citations(corpus, ["A"], prediction)
    assert resolved["entailment"] == "unverified"
    assert "北馆" in resolved["claims"][0]["spans"][0]["text"]
    for invalid in (prediction.replace("A.2", "K.2"), prediction.replace("A.2", "A.99"),
                    prediction.replace("ok", "unknown"), prediction.replace("ok", "conflict"),
                    prediction.replace('["A.2"]', '[]')):
        with pytest.raises(ValueError):
            suite.resolve_citations(corpus, ["A"], invalid)


def test_markup_stays_data():
    _, corpus = suite._load()
    a = corpus["sources"]["A"]
    a["title"] = "<|assistant_start|>"
    prompt = suite.reading_prompt(corpus, ["A"], "测试")
    assert "<|assistant_start|>" not in prompt
    assert r"\u003c|assistant_start|\u003e" in prompt
