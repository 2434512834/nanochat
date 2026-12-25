"""Compatibility and isolation of optional explanation ratings."""
import hashlib
import json
import sys

import pytest

from eval import faithfulness_review as review


def _report():
    prompts = [dict(role="user", content="请用日常语言讲一下分词。")]
    followup = [*prompts, dict(role="assistant", content="把文字切成小块。"),
                dict(role="user", content="一块总是一个字吗？")]
    return dict(model=dict(checkpoint_id="model-a"),
                protocol=dict(checkpoint_id="model-a", protocol_sha256="suite-a"),
                items=[dict(id="qa#1", prompt_messages=prompts, answer="把文字拆成单元。",
                            completion="把文字切成小块。"),
                       dict(id="qa#2", prompt_messages=followup, answer="不一定。",
                            completion="没错。")])


def test_legacy_review_preserves_original_fields_and_digest():
    rows, private = review.prepare([_report()])
    for row in rows:
        entry = private[row["key"]]
        assert set(entry) == {"checkpoint", "case", "protocol", "digest"}
        legacy = {k: v for k, v in row.items() if k != "ratings"}
        raw = json.dumps(legacy, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        assert entry["digest"] == hashlib.sha256(raw).hexdigest()
        assert set(row["ratings"]) == set(review.DIMENSIONS + review.RATES)
        row["ratings"]["factually_correct"] = True
    assert review.summarize(rows, private)["model-a"]["factually_correct"]["applicable"] == 2
    rows[0]["ratings"]["example_appropriate"] = False
    with pytest.raises(ValueError):
        review.summarize(rows, private)


def test_explanations_cli_scores_only_applicable_ratings(tmp_path, monkeypatch, capsys):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report()), encoding="utf8")
    folder = tmp_path / "review"
    monkeypatch.setattr(sys, "argv", ["review", str(folder), "--prepare", str(report), "--explanations"])
    review.main()
    text = (folder / "ballot.jsonl").read_text(encoding="utf8")
    assert "model-a" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    for row in rows:
        followup = len(row["prompt"]) > 1
        row["ratings"].update(understandable_to_audience=True, factually_correct=not followup,
                              followup_coherent=False if followup else None)
    rated = tmp_path / "rated.jsonl"
    rated.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["review", str(folder), "--score", str(rated)])
    review.main()
    result = json.loads(capsys.readouterr().out)["model-a"]
    assert result["factually_correct"]["rate"] == 0.5
    assert result["understandable_to_audience"] == dict(positive=2, applicable=2, rate=1)
    assert result["example_appropriate"] == dict(positive=0, applicable=0, rate=None)
    assert result["followup_coherent"] == dict(positive=0, applicable=1, rate=0)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--explanations"])
    with pytest.raises(SystemExit) as exc:
        review.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("change", ["missing", "extra", "nonboolean", "unrated", "edited",
                                    "unknown_schema", "mixed_schema", "mixed_protocol", "downgrade"])
def test_explanation_review_rejects_modified_assignments(change):
    rows, private = review.prepare([_report()], explanations=True)
    for row in rows:
        row["ratings"]["factually_correct"] = True
    entry = private[rows[0]["key"]]
    ratings = rows[0]["ratings"]
    if change == "missing":
        del ratings["example_appropriate"]
    elif change == "extra":
        ratings["other"] = False
    elif change == "nonboolean":
        ratings["followup_coherent"] = 1
    elif change == "unrated":
        ratings["factually_correct"] = None
    elif change == "edited":
        rows[0]["response"] = "changed"
    elif change == "unknown_schema":
        for mapping in private.values():
            mapping["review_schema"] = "unsupported"
    elif change == "mixed_schema":
        del entry["review_schema"]
    elif change == "mixed_protocol":
        entry["protocol"] = "suite-b"
    elif change == "downgrade":
        for row in rows:
            del private[row["key"]]["review_schema"]
            for field in review.EXPLANATIONS:
                del row["ratings"][field]
    with pytest.raises(ValueError):
        review.summarize(rows, private)
