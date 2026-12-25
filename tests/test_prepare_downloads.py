import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.prepare_downloads import _jsonl, _tiny, adapt


def pair(answer, question="同一个问题"):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def test_dpo_requires_unchanged_prompt_and_distinct_replies():
    good = {"chosen": pair("A"), "rejected": pair("B")}
    assert adapt(good, "dpo") == ("preference", {"prompt": pair("A")[:1], "chosen": "A", "rejected": "B"})
    for bad, reason in [(pair("B", "另一个问题"), "different_prompt"), (pair(" A "), "equal_reply"),
                        (pair("B")[:-1], "unsupported_pair")]:
        assert adapt(dict(good, rejected=bad), "dpo") == (reason, None)


def test_no_lossy_conversion_and_no_original_modification(tmp_path):
    rows = [dict(conversations=pair("a")), dict(conversations=pair("b") + pair("c")),
            dict(conversations=pair("d")), dict(conversations=pair("e"))]
    rows[2]["conversations"][1]["reasoning_content"] = "reason"
    rows[3]["conversations"][1]["tool_calls"] = []
    source = tmp_path / "sft_t2t_mini.jsonl"
    data = "".join(json.dumps(row) + "\n" for row in rows)
    source.write_text(data)
    counts = _jsonl(source, tmp_path)
    assert counts == {"single_turn": 1, "multi_turn": 1, "reasoning": 1, "tools": 1}
    assert source.read_text() == data
    assert json.loads((tmp_path / "sft_multi_turn.jsonl").read_text()) == {
        "messages": rows[1]["conversations"], "source_line": 2}
    assert [json.loads(s)["source_line"] for s in (tmp_path / "sft_review.jsonl").read_text().splitlines()] == [3, 4]


def test_coig_preserves_context():
    raw = dict(instruction="回答问题", input="  资料", output="答案")
    assert adapt(raw, "coig") == ("instruction", {"messages": pair("答案", "回答问题\n  资料")})
    assert adapt(dict(raw, output=[]), "coig") == ("unsupported_qa", None)
    assert adapt(dict(raw, output=""), "coig") == ("unsupported_qa", None)


def test_minimind_empty_reasoning_placeholder_does_not_hide_plain_turns():
    turns = [dict(m, reasoning_content="") for m in pair("a") + pair("b")]
    assert adapt({"conversations": turns}, "sft") == ("multi_turn", {"messages": pair("a") + pair("b")})
    assert all(m["reasoning_content"] == "" for m in turns)
    for value in (None, " ", "reason"):
        turns[-1]["reasoning_content"] = value
        assert adapt({"conversations": turns}, "sft") == ("reasoning", None)
    turns[-1].update(reasoning_content="", tool_calls=[])
    assert adapt({"conversations": turns}, "sft") == ("tools", None)
    assert adapt({"conversations": [dict(turns[0], content=""), turns[1]]}, "sft") == ("other_schema", None)


def test_mid_subset_and_code_do_not_overlap(tmp_path):
    raw = tmp_path / "input.parquet"
    table = pa.table({"category": ["中文文章", "代码", "中文文章"], "source": ["fw22_4_5", "udcode_l2", "fw22_3_4"],
                      "text": ["文章", "    indented", "另一篇"], "license": ["a", "b", "c"], "quality": [1, 2, 3]})
    pq.write_table(table, raw)
    assert _tiny(raw, tmp_path) == {"中文文章": 2, "代码": 1}
    assert pq.read_table(tmp_path / "zh_education.parquet").equals(table.take([0, 2]))
    assert pq.read_table(tmp_path / "code.parquet").equals(table.take([1]))
    pq.write_table(table.set_column(1, "source", pa.array(["bad", "udcode_l2", "fw22_3_4"])), raw)
    with pytest.raises(ValueError, match="education source"):
        _tiny(raw, tmp_path)
