import json
import math

import pytest

from eval.near_overlap import scan_near_overlap


def test_scan_finds_exact_and_lexical_overlap_without_disclosing_training_text(tmp_path):
    cases = [{"id": str(i), "messages": [{"role": "user", "content": text}]}
             for i, text in enumerate(("色彩归类？", "Sort the following long records by timestamp",
                                       "Describe snow formations"))]
    source = tmp_path / "training.jsonl"
    rows = [{"text": "  色彩归类。"}, {"prompt": "Sort the following new records by timestamp"},
            {"messages": [{"role": "user", "content": "Calculate one plus two"}]}]
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    report = scan_near_overlap(cases, [source], threshold=.55, width=4)
    assert report["matches"]["0"] == {"source": str(source), "line": 1, "score": 1.}
    assert .55 <= report["matches"]["1"]["score"] < 1.
    assert "2" not in report["matches"]
    assert report["sources"][0]["rows"] == 3
    boundary = report["matches"]["1"]["score"]
    assert scan_near_overlap(cases, [source], threshold=boundary)["matches"] == report["matches"]
    above_boundary = scan_near_overlap(cases, [source], threshold=math.nextafter(boundary, 1.0))
    assert above_boundary["matches"] == {"0": report["matches"]["0"]}


def _case(name, *prompts):
    return {"id": name, "messages": [{"role": "user", "content": p} for p in prompts]}


def test_containment_requires_contiguous_prompt_and_keeps_first_witness(tmp_path):
    cases = [_case("first", "ＡＢ，中文cd"), _case("again", "ab中文cd", "短"),
             _case("short", "中文cd"), _case("reordered", "abcdefgh")]
    path = tmp_path / "input.jsonl"
    rows = [{"text": "前文" * 5000 + "ab中文cd后文"},
            {"text": "efghxdefgxcdexbcdeixabcdxcdef"},
            {"prompt": "另一个例子ab中文cd"}]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    assert not scan_near_overlap(cases, [path])["matches"]
    result = scan_near_overlap(cases, [path], min_contained_chars=6, threshold=1)
    assert result["matches"] == {key: dict(source=str(path), line=1, score=1.)
                                 for key in ("first", "again")}
    assert result["prompts"] == 5 and result["unique_prompts"] == 4
    assert not scan_near_overlap(cases, [path], min_contained_chars=7)["matches"]
    for length in (True, 0, 3, 5.5):
        with pytest.raises(ValueError, match="length"):
            scan_near_overlap(cases, [path], min_contained_chars=length)


def test_all_prompt_fields_but_no_assistant_or_cross_turn_match(tmp_path):
    path = tmp_path / "mixed.jsonl"
    row = dict(prompt="甲", text="乙", turns=["丙", "答", "丁"],
               messages=[{"role": "user", "content": [{"text": "戊"}, {"text": "己"}]},
                         {"role": "assistant", "content": "答"}])
    path.write_text("\n" + json.dumps(row), encoding="utf8")
    cases = [_case(q, q) for q in ("甲", "乙", "丙", "丁", "戊己", "答", "丙丁")]
    result = scan_near_overlap(cases, [path])
    assert set(result["matches"]) == {"甲", "乙", "丙", "丁", "戊己"}
    assert all(hit["line"] == 2 for hit in result["matches"].values())
    assert "戊己" not in json.dumps(result["sources"], ensure_ascii=False)


@pytest.mark.parametrize("raw", [
    '{"text":"first","text":"second"}', '{"text":"ok","extra":{"x":1,"x":2}}',
    '{"text":"ok","n":NaN}', '{"text":"ok","n":1e999}', '{"prompt":" "}',
    '{"messages":[null]}', '{"messages":[{"role":"user","content":[]}]}',
    '{"turns":"abc"}', '{"messages":[{"role":"assistant","content":"answer"}]}', '[]',
    '{"text":"bad\\ud800"}',
])
def test_invalid_training_rows_are_not_counted_as_clean(tmp_path, raw):
    path = tmp_path / "train.jsonl"
    path.write_text('{"text":"ok"}\n\n' + raw, encoding="utf8")
    with pytest.raises(ValueError, match="train.jsonl:3:"):
        scan_near_overlap([_case("one", "ok")], [path])


def test_cli_blocks_before_model_load_and_report_publication(tmp_path):
    from eval.fixed_scoring import sha256_file
    from scripts import fixed_eval

    suite, source, report = (tmp_path / name for name in ("suite.jsonl", "train.jsonl", "report.json"))
    prompt = "请将下列短语按照时间顺序重新排列"
    case = dict(_case("test", prompt), domain="zh", slice="fixed", metric="exact", answer="ok")
    suite.write_text(json.dumps(case), encoding="utf8")
    source.write_text(json.dumps({"text": "这是长文中的一道原题" + prompt + "以下是答案"}), encoding="utf8")
    args = ["--source", "base", "--device-type", "cpu", "--attention-backend", "sdpa",
            "--suite", str(suite), "--suite-sha256", sha256_file(suite), "--output", str(report),
            "--near-overlap-min-contained-chars", "12", "--near-overlap-action", "error"]
    with pytest.raises(SystemExit):
        fixed_eval.main(args)
    with pytest.raises(RuntimeError, match="Near-overlap audit matched 1 cases"):
        fixed_eval.main([*args, "--near-overlap-jsonl", str(source)])
    assert not report.exists()
