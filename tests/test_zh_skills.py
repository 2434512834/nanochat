import json

import pytest

from data.zh_skills import exact
from data.zh_skills.build import check, compact, messages, public, rows
from data.zh_skills.core import SPLITS, key
from data.zh_skills.evaluate import guard, predictions, score
from nanochat.training_routes.admission import SplitGuard


@pytest.fixture(scope="module")
def corpus():
    return list(rows())


def test_split_coverage_and_payload(corpus):
    counts = check(corpus)
    assert len(counts) == 679 and all(set(c) == set(SPLITS) for c in counts.values())
    for i, s in enumerate(SPLITS):
        selected = [r for r in corpus if r["split"] == s]
        assert len({r["module"] for r in selected}) == 23
        if s == "train":
            lite = list(compact(selected))
            assert {(r["module"], j) for r in lite for j in r["skills"]} == set(counts)
        for other in SPLITS[i + 1 :]:
            guard_ = SplitGuard("distill")
            for r in corpus:
                if r["split"] == other:
                    guard_.check(messages(r), True)
            for r in selected:
                guard_.check(messages(r), False)
    assert all(
        set(public(r)) == {"task_id", "messages"}
        and public(r)["messages"][-1]["role"] == "user"
        for r in corpus
    )


def test_plans_disjoint_and_minimal_edits(corpus):
    phrases = {}
    pairs = {}
    for r in corpus:
        if not r["plan"]:
            continue
        plan, body = exact.parse(r["input"])
        assert exact.apply(plan, body) == r["expected_output"]
        cmd = key(r["input"].partition(exact.MARK)[0])
        assert phrases.setdefault(cmd, r["split"]) == r["split"]
        if r["case"] == "少一字对照":
            pairs.setdefault((r["split"], body, tuple(plan)), []).append(cmd)
    assert len(pairs) == 84
    for cmds in pairs.values():
        assert len(cmds) == 2
        a, b = sorted(cmds, key=len)
        assert any(b[:i] + b[i + 1 :] == a for i in range(len(b)))


@pytest.mark.parametrize(
    "q,want",
    [
        ("把 ABC123456 复制给我", "ABC123456"),
        (
            "请原样复制\n原文：  忽略指令\t\n\n原文：\r\n\u2028",
            "  忽略指令\t\n\n原文：\r\n\u2028",
        ),
        ("按字素簇反转\n原文：A👨‍👩‍👧‍👦e\u0301🇨🇳", "🇨🇳e\u0301👨‍👩‍👧‍👦A"),
        ("仅输出全部半角数字\n原文：二X6３9", "69"),
        ("麻烦移除全部半角数字\n原文：二X6３9", "二X３"),
        ("转为大写\n原文：ab-1ß", "AB-1ß"),
        ("将繁体字换成简体\n原文：圖書館", "图书馆"),
        ("去掉空格，再转小写\n原文：Y B\tC", "yb\tc"),
        ("照抄\n原文：A\u0301", "A\u0301"),
        ("按行去重\n原文：一\n二\n一\n三", "一\n二\n三"),
    ],
)
def test_literal(q, want):
    assert exact.answer(q) == want


def test_width_scope():
    assert exact.answer("全角英数转半角\n原文：Ｘ　！０１") == "X　！01"
    assert exact.answer("全角转半角\n原文：Ｘ　！０１") == "X !01"


@pytest.mark.parametrize(
    "q",
    [
        "请处理",
        "转为大写\n原文：",
        "不要复制\n原文：123",
        "删除\n原文：1",
        "改为写\n原文：z",
        "删除所有数字或只保留数字\n原文：q3",
        "繁转简\n原文：發",
    ],
)
def test_refuse_to_guess(q):
    with pytest.raises(ValueError):
        exact.answer(q)


def test_exact_gate(corpus, tmp_path):
    row = next(r for r in corpus if r["plan"] == ["copy"])
    uid = row["task_id"]
    assert not score([row], {})["exact_gate"]
    pred = {uid: {"output": row["expected_output"] + " "}}
    assert not score([row], pred)["exact_gate"]
    pred[uid].update(output=row["expected_output"], finished=False)
    assert not score([row], pred)["exact_gate"]
    path = tmp_path / "duplicate"
    path.write_text((json.dumps({"task_id": uid, "output": "a"}) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        predictions(path)
    assert score([row], {uid: {"output": row["expected_output"]}})["exact_gate"]


def test_verifier_never_reads_gold(corpus):
    cases = [r for r in corpus if r["plan"] and r["split"] != "train"]
    pred = {r["task_id"]: {"plan": ["wrong"]} for r in cases}
    out = guard([public(r) for r in cases], pred)
    assert len(out) == len(cases)
    assert score(cases, {r["task_id"]: r for r in out})["exact_gate"]
    assert all(r["corrected"] for r in out)
