import json

import pytest

from advanced_llm.comparison import compare, grade, protocol
from advanced_llm.config import Recipe
from advanced_llm.search import candidates


def test_search_enumerates_unique_configs():
    grid = candidates(Recipe(), [1, 2, 4], [0, 2], [1, 0.25])
    assert len(set(grid.values())) == 12
    assert len({r.training for r in grid.values()}) == 1
    with pytest.raises(ValueError):
        candidates(Recipe(), [1, 1], [0], [1])
    with pytest.raises(ValueError):
        candidates(Recipe(), [1], [1], [1])


def test_blind_questions_incomplete_answers_and_protocol(tmp_path):
    export = protocol()
    assert len(export["questions"]) == 109
    assert all(
        set(q) == {"id", "suite", "messages"} and q["messages"][-1]["role"] == "user"
        for q in export["questions"]
    )
    local = [dict(suite=q["suite"], id=q["id"], prediction="", stop="budget") for q in export["questions"]]
    predictions = grade(local)
    assert not any(r["passed"] for r in predictions)
    result = dict(
        completed=True,
        checkpoint="fixture",
        identity={
            "config": {
                "evaluation": {
                    "max_new_tokens": 512,
                    "web": True,
                    "reasoning": True,
                    "long_tasks": False,
                    "seed": 781,
                }
            }
        },
    )
    (tmp_path / "result.json").write_text(json.dumps(result))
    (tmp_path / "predictions.json").write_text(json.dumps(predictions))
    info = dict(
        protocol_sha256=export["protocol_sha256"],
        model_version="fixture",
        generated_at="2026-12-24T00:00:00+08:00",
        answers=[],
    )
    report = compare(tmp_path, info)
    assert not report["complete"]
    assert all(s["gap_percentage_points"] is None for s in report["scores"].values())
    with pytest.raises(ValueError, match="mismatch"):
        compare(tmp_path, dict(info, protocol_sha256="wrong"))
    with pytest.raises(ValueError, match="duplicate"):
        grade(local + local[:1])
    with pytest.raises(ValueError, match="Unexpected"):
        grade([dict(local[0], id="unknown")])


def test_reference_eos_counts_first_stop_and_excludes_leftover_padding():
    from advanced_llm.local_reference import unpack

    assert unpack([1, 9, 8, 8], [8, 9]) == ([1], "end", 2)
    assert unpack([8, 8], [8, 9]) == ([], "end", 1)
    assert unpack([1, 2, 3], [8, 9]) == ([1, 2, 3], "budget", 3)
