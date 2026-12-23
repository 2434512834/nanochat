"""Negative controls for the archived Chinese paired-recall probe."""

import json

import pytest

from research.advanced_llm import paired_recall as probe


def report():
    return json.loads((probe.ARCHIVE.parent / "A1_paired_recall.json").read_bytes())


def test_replay_and_controls():
    archived = probe.ARCHIVE.parent / "A1_paired_recall.json"
    assert (
        probe.digest(archived.read_bytes())
        == "8a4d2d4cece9bc03d91ac3774fdd87970700f7d3d07f235cb536ff3a4f7790c2"
    )
    r = report()
    probe.validate(r)
    rows = r["snapshots"]["4"]["rows"]
    for row in rows:
        row["prediction"] = row["expected"]
        row.update(stop="end", output_tokens=4)
    good = probe.summarize(rows)
    for group, scores in good.items():
        assert scores["exact"] == scores["format"] == scores["end"] == 8
        assert scores["both_correct"] == 4
        assert scores["changed_pairs"] == (0 if group == "absent" else 4)
    copies = [r for r in rows if r["group"] == "copy"]
    copies[0]["prediction"] = "编号 " + copies[0]["expected"]
    copies[1]["prediction"] = "1" + copies[1]["expected"]
    copies[2]["prediction"] = copies[3]["prediction"]
    scores = probe.summarize(rows)["copy"]
    assert scores["exact"] == 5 and scores["contains_number"] == 6
    assert scores["format"] == 6 and scores["both_correct"] == 2


@pytest.mark.parametrize(
    "change",
    [
        "budget",
        "score",
        "checkpoint",
        "tokenizer",
        "missing",
        "duplicate",
        "prompt",
        "answer",
        "stop",
        "length",
        "failure",
    ],
)
def test_archive_rejects_drift(change):
    r = report()
    obj = r["snapshots"]["2"]
    rows = obj["rows"]
    if change == "budget":
        obj["budget"]["targets"] += 1
    elif change == "score":
        obj["scores"]["late"]["exact"] += 1
    elif change == "checkpoint":
        obj["checkpoint"] = probe.SNAPSHOTS[4]
    elif change == "tokenizer":
        r["tokenizer"] = ""
    elif change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "prompt":
        for rec in r["snapshots"].values():
            rec["rows"][0]["text_sha256"] = "0" * 64
    elif change == "answer":
        rows[0]["expected"] = "0000"
    elif change == "stop":
        rows[0].update(stop="end", output_tokens=16)
    elif change == "length":
        rows[0]["input_tokens"] = probe.MAX_PROMPT + 1
    else:
        rows[0]["error"] = "context_budget"
    with pytest.raises(ValueError):
        probe.validate(r)


def test_prefix_is_bound_to_original_training_trace():
    r = probe.reference()
    ident = json.loads(json.dumps(r["identity"]))
    model = ident["config"]["model"]
    model["layers"] = tuple(model["layers"])
    state = dict(identity=ident, cursor=2, steps=r["steps"][:2])
    probe.check_state(r, 2, state, probe.SNAPSHOTS[2])
    with pytest.raises(ValueError, match="Wrong checkpoint"):
        probe.check_state(r, 2, state, probe.SNAPSHOTS[4])
    with pytest.raises(ValueError, match="prefix"):
        probe.check_state(r, 2, dict(state, steps=r["steps"][2:]), probe.SNAPSHOTS[2])
    model["context"] = 2048
    with pytest.raises(ValueError, match="prefix"):
        probe.check_state(r, 2, state, probe.SNAPSHOTS[2])
