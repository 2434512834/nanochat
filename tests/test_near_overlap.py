import json
import math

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
