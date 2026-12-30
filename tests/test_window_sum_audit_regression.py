import json

import pytest

from experiments.arithmetic.check_window_sum import audit
from experiments.arithmetic.window_sum import pair, predict, reference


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


def test_audit_redecodes_raw_trajectory_and_counts_model_carries(tmp_path):
    row = {"terms": ["01", 2], "answer": "3"}
    assert pair("01", 2) == pair("002", 1)
    (tmp_path / "train.jsonl").write_text("")
    (tmp_path / "val.jsonl").write_text(json.dumps(row))
    results = tmp_path / "results.json"

    def run(raw, subtotal="3", ended=True):
        event = {"raw": raw, "subtotal": subtotal}
        if ended is not None:
            event["ended"] = ended
        results.write_text(json.dumps([dict(row, output=subtotal, trace=[event])]))
        return audit(tmp_path)

    raw = reference("1", "2")
    assert run(raw)["trace_exact_match"] == 1
    first_audit = (tmp_path / "audit.json").read_bytes()
    report = run(raw.replace("A3:0", "A3:1"))
    assert (tmp_path / "audit.json").read_bytes() == first_audit
    assert len(list(tmp_path.glob("audit-*.json"))) == 1
    assert report["expression_accuracy"] == 1
    assert report["trace_exact_match"] == 0
    assert report["carry_accuracy"] == 11 / 12
    assert run(raw, ended=None)["termination_evidence"] == "unverified_legacy"
    with pytest.raises(ValueError, match="disagree"):
        run("INVALID")
    with pytest.raises(ValueError, match="disagree"):
        run(raw, "4")
    with pytest.raises(ValueError, match="disagree"):
        run(raw, ended=False)


def test_overflow_in_one_generated_chain_does_not_abort_peers(monkeypatch):
    from types import SimpleNamespace
    from experiments.arithmetic import window_sum

    tok = SimpleNamespace(get_bos_token_id=lambda: 0, encode_special=lambda _: 1,
                          encode=lambda text: list(map(ord, text)), decode=lambda ids: "".join(map(chr, ids)))
    answers = iter([reference("999999999999", "1"), reference("0", "1"), reference("1", "1")])
    monkeypatch.setattr(window_sum, "generate_rows", lambda model, prompts, eos:
                        [tok.encode(next(answers)) + [eos] for _ in prompts])
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=99))
    predictions = predict(model, tok, [["0999999999999", "01", "1"], [0, "01", 1], ["-1", 2]])
    assert predictions[0]["status"] == "subtotal_overflow"
    assert predictions[0]["trace"][0]["subtotal"] == "1000000000000"
    assert predictions[1]["output"] == "2" and all(t["ended"] for t in predictions[1]["trace"])
    assert predictions[2]["status"] == "invalid_input"
