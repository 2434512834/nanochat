import json

import pytest

from eval.near_overlap import scan_near_overlap


@pytest.mark.parametrize("question,same,different", [
    ("1+1=2", "１ ＋ １ ＝ ２。", ["112", "1-1=2", "1.12"]),
    ("3-2=1", "3 − 2 = 1", ["321", "3+2=1"]),
    ("2*3=6", "2 × 3 = 6", ["236", "2/3=6"]),
    ("6/3=2", "6 ÷ 3 = 2", ["632", "6*3=2"]),
    ("-1.2", "−１.２", ["12", "1.2", "-12"]),
])
def test_numeric_overlap_keeps_operators(tmp_path, question, same, different):
    source = tmp_path / "train.jsonl"
    rows = different + [same]
    source.write_text("".join(json.dumps({"prompt": t}) + "\n" for t in rows), encoding="utf8")
    cases = [{"id": "held", "messages": [{"role": "user", "content": question}]}]
    result = scan_near_overlap(cases, [source], min_contained_chars=4)
    assert result["matches"] == {"held": {"line": len(rows), "source": str(source), "score": 1.}}


def test_equation_inside_document_is_detected(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"text": "示例 1 + 1 = 2。"}), encoding="utf8")
    cases = [{"id": "held", "messages": [{"role": "user", "content": "1+1=2"}]}]
    assert scan_near_overlap(cases, [path], min_contained_chars=4)["matches"]["held"]["line"] == 1
