import pytest

from experiments.serial_text import score


def result(target, output, stop="eos", sample="s", group="public", raw=None):
    row = {"sample_id": sample, "group": group, "target": target}
    prediction = dict(tokens=[65, 260], stop=stop, output=output,
                      raw_hex=output.encode().hex() if raw is None else raw)
    return score.judge(row, prediction)


@pytest.mark.parametrize("answer", ["A", "aa", "000", "中文，🙂", "  X \n", "e\u0301", " "*24])
def test_exact_keeps_spaces_and_codepoints(answer):
    r = result(answer, answer)
    assert r["correct"] and r["error"] == "ok" and not any(r[k] for k in score.FLAGS)
    assert score.summarize([r])["public"]["by_length"][str(len(answer))]["correct"] == 1


@pytest.mark.parametrize(("out", "error"), [
    ("", "empty"), ("A", "truncated"), ("AB", "truncated"), ("ABD", "substitution"),
    ("ABCC", "repeated"), ("ABABC", "repeated"), ("ABCABC", "repeated"),
    (" ABC", "extra_affix"), ("ABC\n", "extra_affix"), ("「ABC」", "extra_affix"),
    ("AC", "shorter"), ("AXBC", "longer"), ("abc", "substitution"),
])
def test_errors(out, error):
    r = result("ABC", out)
    assert not r["correct"] and r["error"] == error
    assert r["output"] == out


def test_no_normalization_or_invalid_stop():
    assert not result("é", "e\u0301")["correct"]
    assert not result("A", "A", raw="42")["correct"]
    for stop in ["limit", "unexpected_control", "invalid_utf8"]:
        assert not result("A", "A", stop)["correct"]
    with pytest.raises(ValueError):
        result("", "")
    with pytest.raises(ValueError):
        score.judge({"target": "X"}, dict(target="Y", output="Y", stop="eos", raw_hex="59"))


def test_count_once_and_overlapping_diagnostics():
    rows = [result("ABC", x, sample=i) for i, x in enumerate(["ABC", "「ABC」", "AB", "ABCABC"])]
    s = score.summarize(rows)["public"]
    assert s["total"] == 4 and s["correct"] == 1
    assert s["exact_rate"] == s["repeated_rate"] == s["truncated_rate"] == .25
    assert s["extra_prefix_rate"] == .25
    assert s["extra_suffix_rate"] == s["extra_affix_rate"] == .5
    assert s["stops"] == {"eos": 4}
    assert s["errors"] == dict(truncated=1, repeated=1, extra_affix=1)
    with pytest.raises(ValueError, match="duplicate"):
        score.summarize(rows + [rows[0]])


@pytest.mark.parametrize("group", list("ABCDE"))
def test_thresholds_are_per_complete_suite(group):
    s = {g: dict(total=100, correct=n) for g, n in zip("ABCDE", [99, 98, 98, 95, 90])}
    assert score.passes(s)
    assert not score.passes({})
    assert not score.passes({**s, "public": dict(total=3, correct=3)})
    for total, correct in [(100, s[group]["correct"] - 1), (99, 99), (101, 100), (100, 101)]:
        assert not score.passes({**s, group: dict(total=total, correct=correct)})
    del s[group]
    assert not score.passes(s)
