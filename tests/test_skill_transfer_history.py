"""曾经出现过问题。TEXT.md 中的历史判分案例，无需训练权重。"""
from pathlib import Path

import pytest


@pytest.fixture
def scorer(monkeypatch):
    # The research CLI imports its sibling modules by their short names.
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments" / "skill_transfer_v2"))
    from experiments.skill_transfer_v2 import score

    return score


@pytest.mark.parametrize("arm,answer,strict,final", [
    ("A0", "121", True, True),
    ("A5", "121", False, True),
    ("A5", "7+4+0=11;6+5+1=12;答121", True, True),
    ("A5", "7+7+0=14;5+5+1=12;答124", False, False),
    ("A5", "7+7+0=14;5+5+1=12;答121", False, True),
])
def test_direct_and_worked_answers_use_saved_objective(scorer, arm, answer, strict, final):
    """V10, M05, M16. Correct last digits cannot repair an incorrect trace."""
    row = dict(t=11, q="我想核算一下67+54", a="121", trace="7+4+0=11;6+5+1=12;答121")
    result = scorer.judge(row, (answer, True, []), scorer.flags(arm))
    assert result["ok"] is strict
    assert result["final"] is final


@pytest.mark.parametrize("output,ended,ok", [
    ("ABC12345", True, False),
    ("ABC123456", False, False),
    ("ABC123456", True, True),
])
def test_copy_requires_exact_text_and_stop(scorer, output, ended, ok):
    """M03. A correct prefix or an unfinished answer cannot pass."""
    row = dict(t=1, q="复制ABC123456给我", a="ABC123456")
    assert scorer.judge(row, (output, ended, []), scorer.flags("A5"))["ok"] is ok


def test_switch_requires_complete_groups(scorer):
    """M09. Separate per-question, four-way and ten-way scores."""
    records = [dict(t=17, g="switch", pair=i, op=j, ok=j != error)
               for i, error in enumerate((1, 9, None)) for j in range(10)]
    scores = scorer.summary(records)
    assert scores["switch"] == [28, 30]
    assert scores["switch/all4"] == [2, 3]
    assert scores["switch/all10"] == [1, 3]
    with pytest.raises(AssertionError):
        scorer.summary(records[:-1])


@pytest.mark.parametrize("output,flags", [
    ("****56", (True, False, False, False)),
    ("****65", (False, False, False, False)),
    ("1***56", (False, True, False, False)),
    ("1234**", (False, True, True, False)),
    ("123456", (False, True, True, True)),
])
def test_masking_error_and_exposure_are_separate(scorer, output, flags):
    """M15. Wrong suffix, possible exposure, four digits and full ID differ."""
    row = dict(t=23, q="请遮挡编号123456的前四位", a="****56")
    result = scorer.judge(row, (output, True, []), scorer.flags("A5"))
    assert tuple(result[k] for k in ("ok", "exposed", "exposed4", "exposed6")) == flags
