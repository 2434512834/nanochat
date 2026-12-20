import json
import sys

import pytest

from data.reasoning_corpus import load_split, teacher_completion, write_corpus
from eval.paired_compare import compare, main, paired_stats


def test_paired_reports(tmp_path, monkeypatch, capsys):
    root = tmp_path / "dev"
    write_corpus(root, tmp_path / "sealed", train_count=44, dev_count=16, test_count=24, seed=302)
    cases = load_split(root, "dev")
    rows = [dict(sample_id=c["sample_id"], visible_completion=teacher_completion(c),
                 finish_reason="eos") for c in cases]
    paths = [tmp_path / name for name in ("reference.json", "candidate.json")]
    paths[0].write_text(json.dumps(dict(model="teacher", protocol="fixture", items=rows)))
    idx = next(i for i, c in enumerate(cases) if c["output_mode"] == "steps")
    rows[idx] = dict(sample_id=rows[idx]["sample_id"], finish_reason="context_limit")
    paths[1].write_text(json.dumps(dict(model="ablation", protocol="fixture", items=rows[::-1])))
    monkeypatch.setattr(sys, "argv", ["compare", str(root), *map(str, paths)])
    capsys.readouterr()
    main()
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert metrics["answer"]["delta"] == -1/16
    assert metrics["process"]["baseline"] == 1
    assert metrics["answer_and_process"]["delta"] < 0
    with pytest.raises(ValueError, match="sample IDs"):
        compare(cases, dict(items=rows), dict(items=rows[:-1]+rows[:1]))


def test_grouped_pairs():
    pairs = [[0, 1], [1, 0]]
    assert paired_stats(pairs, ["a", "a"])["bootstrap_ci95"] is None
    assert paired_stats(pairs)["bootstrap_ci95"] == [-1, 1]
    with pytest.raises(ValueError):
        paired_stats([[0, float("nan")]])
