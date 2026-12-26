import json

import pytest

from experiments.arithmetic.check_window_sum import audit


def test_short_trace_and_history(tmp_path):
    (tmp_path / "train.jsonl").write_text("")
    row = {"terms": ["1", "2", "4"], "answer": "7"}
    (tmp_path / "val.jsonl").write_text(json.dumps(row))
    prediction = dict(row, trace=[{"raw": "", "subtotal": None}], output=None)
    results = tmp_path / "results.json"
    results.write_text(json.dumps([prediction]))
    audit(tmp_path)
    report = json.loads((tmp_path / "audit.json").read_text())
    assert report["failed_predictions"] == report["skipped_steps"] == 1
    assert report["correct"] == 0
    previous = tmp_path / "previous.jsonl"
    previous.write_text(json.dumps({"prompt": "4+3="}))
    with pytest.raises(ValueError):
        audit(tmp_path, [previous])
    prediction.update(trace=[{"raw": "", "subtotal": "3"}], output="3")
    results.write_text(json.dumps([prediction]))
    with pytest.raises(ValueError, match="disagree"):
        audit(tmp_path)


def test_audit_rejects_reordered_duplicate_expressions(tmp_path):
    rows = [{"terms": terms, "answer": "7"} for terms in (["1", "2", "4"], ["4", "2", "1"])]
    (tmp_path / "train.jsonl").write_text("")
    (tmp_path / "val.jsonl").write_text("\n".join(map(json.dumps, rows)))
    predictions = [dict(row, trace=[{"raw": "", "subtotal": None}], output=None) for row in rows]
    (tmp_path / "results.json").write_text(json.dumps(predictions))
    with pytest.raises(ValueError, match="duplicate or overlapping"):
        audit(tmp_path)
    assert not (tmp_path / "audit.json").exists()
