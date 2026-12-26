"""Citation compatibility, source coverage and paired full-corpus scoring."""

import json
from copy import deepcopy

import pytest

from data.zh_skills.publish import encode, publish
from data.zh_skills.tracks import _applied
from eval.fixed_scoring import fingerprint_protocol
from eval.zh_retrieval import compare, main, material_views, prepare
from eval.zh_scoring import load_rows, score_turn
from nanochat.reasoning.scaling import Policy, search
from nanochat.reasoning.zh_citation import parse_citation
from nanochat.reasoning.zh_verification import public_check


def _case(index):
    row = _applied("citation", "dev", index, 42)[1]
    return tuple(m["content"] for m in row["messages"])


@pytest.mark.parametrize("split", ("train", "dev", "test", "ood"))
def test_all_contracts_from_public_text_alone(split):
    for index in range(24):
        source, row = _applied("citation", split, index, 77)
        prompt, answer = (m["content"] for m in row["messages"])
        check = public_check(prompt)
        assert check(answer).status == "passed"
        assert check(row["rejected"]).status == "failed"
        for invalid in (
            '{"answer":"资料不足","confidence":0,"evidence":[]}',
            "{}",
            "",
            answer.replace("{", '{"state":"确认",', 1),
            '{"state":NaN}',
        ):
            assert check(invalid).status == "failed"
        request, target = (m["content"] for m in source["messages"])
        assert public_check(request)(target).status == "uncertain"


def test_visible_conflict_both_quotes_required_in_search():
    prompt, correct = _case(2)
    views, trace = material_views(prompt, 10)
    assert len(trace["eligible"]) == 2 and not trace["missed"]
    assert all(public_check(view)(correct).status == "passed" for view in views.values())
    value = json.loads(correct)
    assert value["state"] == "冲突"
    quotes = value["citations"]
    for bad in (quotes[:1], quotes[::-1], quotes * 2, [dict(quotes[0], quote="编造"), quotes[1]]):
        assert public_check(prompt)(json.dumps(dict(value, citations=bad))).status == "failed"
    one = {"state": "确认", "answer": quotes[0]["quote"].split("为")[-1][:-1], "citations": quotes[:1]}
    drafts = iter([json.dumps(one), correct])
    result = search(
        views["retrieved"],
        lambda *_: (next(drafts), 8),
        Policy(verification="public", candidates=2, refinements=0, routing="fixed"),
    )
    assert result["answer"] == correct
    assert [s["verification_status"] for s in result["trace"]] == ["failed", "passed"]


def test_do_not_infer_absence_from_unreadable_sources_or_bad_units():
    # Scenario.variant rotates each four-field cycle.
    prompt, answer = _case(27)
    case = parse_citation(prompt)
    assert case.field == "名额"
    page = case.support[0]
    lines = prompt.splitlines()
    for bad in (
        prompt.replace(page.text, page.text.replace("为", "并非为")),
        prompt.replace(page.text, page.text.replace("人", "件")),
        prompt.replace(case.day, "2025-02-29"),
        "\n".join([*lines[:-1], lines[1], lines[-1]]),
        "\n".join([lines[0], lines[-1]]),
    ):
        assert public_check(bad)(answer).status == "uncertain"
    window = page.since + "至" + page.until
    day_only = prompt.replace(window, case.day + "至" + case.day)
    assert public_check(day_only)(answer).status == "passed"
    expired = prompt.replace(window, page.since + "至" + page.since)
    assert public_check(expired)(answer).status == "failed"
    _, missing = _case(1)
    assert public_check(expired)(missing).status == "passed"


def test_retrieval_top_k_is_real_not_gold_filled():
    prompt, answer = _case(2)
    one, trace = material_views(prompt, 1)
    assert len(trace["top_k"]) == 1 and trace["missed"]
    assert public_check(one["retrieved"])(answer).status == "failed"
    assert public_check(one["direct"])(answer).status == "passed"
    missing, answer = _case(1)
    for text in material_views(missing, 64)[0].values():
        assert public_check(text)(answer).status == "passed"
    for k in (True, 0, 65):
        with pytest.raises(ValueError):
            material_views(prompt, k)


@pytest.fixture
def material(tmp_path):
    source = tmp_path / "source"
    publish(
        {"seed": 42, "tracks": {"citation": {}}, "groups": {"train": 1, "dev": 3, "test": 1, "ood": 1}}, source
    )
    data = tmp_path / "rag"
    main(["prepare", "--suite", str(source / "dev.jsonl"), "--output", str(data), "--k", "1"])
    return data


def _report(data, mode):
    digest = json.loads((data / "manifest.json").read_bytes())["files"][mode + ".jsonl"]
    rows = load_rows(data / (mode + ".jsonl"), digest)
    protocol = fingerprint_protocol(
        suite_sha256=digest, tokenizer_sha256="a" * 64, checkpoint_id="fixture", settings={"mode": "free"}
    )
    items = []
    for row in rows:
        user, reply = row["messages"]
        answer = reply["content"]
        item = {
            "id": row["id"] + "#1",
            "group_id": row["group_id"],
            "prompt_messages": [user],
            "answer": answer,
            "completion": answer,
            "finish_reason": "eos",
        }
        item.update(score_turn(row, answer, item))
        items.append(item)
    return {
        "protocol": protocol,
        "model": {"checkpoint_id": "fixture"},
        "suite": {"sha256": digest},
        "items": items,
    }


def test_interventions_change_only_visible_material_and_publish_once(material):
    manifest = json.loads((material / "manifest.json").read_bytes())
    assert manifest["questions"] == 3 and manifest["retrieval"]["questions_with_miss"] >= 1
    before, after = (_report(material, view)["items"] for view in ("direct", "retrieved"))
    assert any(d["prompt_messages"] != r["prompt_messages"] for d, r in zip(before, after))
    for d, r in zip(before, after):
        a, b = (item.pop("prompt_messages")[0]["content"].splitlines() for item in (d, r))
        assert (a[0], a[-1]) == (b[0], b[-1])
        assert d == r
    with pytest.raises(FileExistsError):
        prepare(material.parent / "source" / "dev.jsonl", material)
    with pytest.raises(ValueError, match="SHA256"):
        prepare(material.parent / "source" / "dev.jsonl", material.parent / "new", suite_sha256="f" * 64)


def test_cli_rejects_mismatches_and_marks_even_exact_hidden_quote_guesses(material, tmp_path):
    direct, retrieved, dest = [tmp_path / n for n in ("d.json", "r.json", "paired.json")]
    direct.write_bytes(encode(_report(material, "direct")))
    report = _report(material, "retrieved")
    retrieved.write_bytes(encode(report))
    main(
        [
            "compare",
            "--data",
            str(material),
            "--direct",
            str(direct),
            "--retrieved",
            str(retrieved),
            "--output",
            str(dest),
        ]
    )
    result = json.loads(dest.read_bytes())
    assert result["summary"]["direct"]["accuracy"] == 1
    assert result["summary"]["retrieved"]["outcomes"]["invisible_support"] >= 1
    assert result["summary"]["retrieved"]["invalid_sources"] >= 1
    assert result["accuracy_delta"] < 0
    for tweak in ("duplicate", "missing", "protocol", "bad_prompt", "false_score"):
        bad = deepcopy(report)
        if tweak == "duplicate":
            bad["items"].append(bad["items"][0])
        elif tweak == "missing":
            bad["items"].pop()
        elif tweak == "protocol":
            bad["protocol"]["settings"]["mode"] = "verified"
        elif tweak == "bad_prompt":
            bad["items"][0]["prompt_messages"] = []
        else:
            bad["items"][0]["correct"] = False
        retrieved.write_bytes(encode(bad))
        with pytest.raises(ValueError):
            compare(material, direct, retrieved)
    (material / "trace.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="trace"):
        compare(material, direct, retrieved)


def test_reading_errors_differ_from_expired_citations_and_invalid_outputs(material, tmp_path):
    paths = []
    for variant in ("direct", "retrieved"):
        report = _report(material, variant)
        rows = [json.loads(s) for s in (material / (variant + ".jsonl")).read_bytes().splitlines()]
        for i, (row, item) in enumerate(zip(rows, report["items"])):
            item["completion"] = [row["rejected"], "?", ""][i]
            if i == 2:
                item["finish_reason"] = "rejected"
            item.update(score_turn(row, item["answer"], item))
        path = tmp_path / (variant + ".json")
        path.write_bytes(encode(report))
        paths.append(path)
    result = compare(material, *paths)
    assert result["summary"]["direct"]["outcomes"] == {"blocked": 1, "reading_error": 1, "invalid": 1}
    assert result["summary"]["retrieved"]["invalid_sources"] == 1


def test_no_valid_draft_is_not_verification_failure(material, tmp_path):
    paths = []
    for variant in ("direct", "retrieved"):
        report = _report(material, variant)
        paths.append(tmp_path / (variant + ".json"))
        for item in report["items"]:
            item.update(
                finish_reason="rejected", completion="", correct=False, search={"action": "no_completed_candidate"}
            )
        paths[-1].write_bytes(encode(report))
    report = compare(material, *paths)
    for variant in ("direct", "retrieved"):
        assert report["summary"][variant]["outcomes"] == {"no_candidate": 3}
