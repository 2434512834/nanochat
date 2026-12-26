"""Grouped Chinese facts, constrained editing, and train-only revision admission."""

from hashlib import sha256
import json
import re

import pytest

from data.zh_skills.curriculum import SPLITS, generate_group
from data.zh_skills.publish import encode, publish
from data.zh_skills.revision import _review, publish_revisions
from eval.zh_scoring import load_rows
from nanochat.training_routes.encoding import encode_row
from scripts import review_zh
from tokenizer_test_helpers import make_tokenizer
from zh_test_helpers import last_reply


@pytest.mark.parametrize("split", SPLITS)
def test_enhanced_style_keeps_controls_and_diversifies_actions(split):
    actions = set()
    for i in range(8):
        rows = generate_group("style", split, i, generalization=True,
                              min_value=10**9 - 1, max_value=10**9)
        assert len(rows) == 5
        for level, row in enumerate(rows[:4]):
            assert row["messages"][0]["content"].startswith(f"精简等级 {level}，")
            assert all(x in last_reply(row) for x in row["protected"] + row["negations"])
            assert re.findall(r"\d+", last_reply(row)) == row["numbers"]
            if level:
                assert len(last_reply(row)) < len(last_reply(rows[level-1]))
        actions.add(rows[0]["protected"][4])
        assert len(last_reply(rows[-1])) <= rows[-1]["max_chars"]
    assert len(actions) == 8
    assert "发放" in last_reply(generate_group("style", split, 1)[0])


def test_one_fact_many_instructions_and_held_out_orders():
    orders = {}
    for split in SPLITS:
        orders[split] = set()
        for i in range(16):
            group = generate_group("language", split, i, generalization=True)
            assert len(group) == 10
            assert group[0]["messages"] == generate_group("language", split, i)[0]["messages"]
            facts = group[1:]
            assert len({row["group_id"] for row in group}) == 1
            source = facts[0]["source"]
            assert all(row["messages"][0]["content"].endswith("原文：" + source) for row in facts)
            values = {r["skill"]: last_reply(r) for r in facts}
            slots = facts[0]["slots"]
            fields = {"主语": slots["subject"], "动作": slots["action"], "宾语": slots["object"]}
            assert values["fact_who"] == values["fact_subject"] == slots["subject"]
            assert values["fact_object"] == slots["object"]
            assert values["fact_action"] == slots["action"]
            assert values["fact_concise"] == source.replace(slots["origin"], "")
            assert values["fact_refined"] == source.replace(slots["origin"] + slots["attribute"], "")
            assert values["fact_known"] == "是" and values["fact_unknown"] == "原文没有说明。"
            command = facts[-1]["messages"][0]["content"]
            order = tuple(command[1:command.index("的顺序")].split("、"))
            orders[split].add(order)
            assert values["fact_compose"] == "/".join(fields[x] for x in order)
            assert ("composition" in facts[-1]["generalization"]) == (split != "train")
    assert orders["train"].isdisjoint(orders["dev"] | orders["test"])
    assert all(len(keys) == 3 for keys in orders["ood"])


def test_review_recovers_subject_and_degree_and_rejects_wrong_reference():
    row = dict(sample_id="sample", group_id="group", domain="fact_refined", messages=[
        dict(role="user", content="精炼改写，只删除“自家院子里种的甜”，其他字和标点照抄。\n原文：奶奶最爱吃自家院子里种的甜葡萄。"),
        dict(role="assistant", content="奶奶最爱吃葡萄。"),
    ])
    review = _review(row, "我喜欢吃葡萄。", 0)
    assert review["critique"] == ["主语改变", "喜好程度或肯否改变"]
    assert review["revision"] == "奶奶最爱吃葡萄。"
    assert _review(row, "奶奶最爱吃葡萄。", 0)["status"] == "already_correct"
    assert _review(row, "奶奶最爱吃葡萄。我也是。", 0)["status"] == "review_required"
    row["messages"][-1]["content"] = "我喜欢吃葡萄。"
    with pytest.raises(ValueError, match="independent"):
        _review(row, "我喜欢吃葡萄。", 0)


@pytest.fixture
def course(tmp_path):
    root = tmp_path / "course"
    manifest = publish(dict(seed=42, tasks=["language"], groups=dict.fromkeys(SPLITS, 8),
                            generator=dict(generalization=True)), root)
    for split in SPLITS[1:]:
        path = root / f"{split}.jsonl"
        assert len(load_rows(path, manifest["files"][path.name])) == 80
    return root


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_cli_revisions_and_actual_training_formats(course, tmp_path):
    out = tmp_path / "revised"
    review_zh.main(["--revision-data", str(course), "--output", str(out)])
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["verdicts"] == {"admitted": 16}
    assert manifest["synthetic"] and manifest["candidates_sha256"] is None
    assert manifest == publish_revisions(course, tmp_path / "again")
    with pytest.raises(FileExistsError):
        publish_revisions(course, out)
    for name, digest in manifest["files"].items():
        assert sha256((out / name).read_bytes()).hexdigest() == digest
    tok = make_tokenizer()
    for review, critique, fixed, pair in zip(*(read(out / f"{key}.jsonl")
                                              for key in ("reviews", "critique", "rft", "dpo")), strict=True):
        response = json.loads(last_reply(critique))
        assert response["critique"] == review["critique"]
        assert response["revision"] == pair["chosen"] == last_reply(fixed)
        assert pair["rejected"] == review["draft"] != pair["chosen"]
        assert pair["parent_id"] == review["sample_id"]
        assert pair["rejected"] in critique["messages"][0]["content"]
        for row, mode in ((fixed, "distill"), (critique, "distill"), (pair, "dpo")):
            encoded, = encode_row(row, mode, tok, 1024)
            assert len(encoded) == (2 if mode == "dpo" else 1)
            assert all(-100 in labels and any(x >= 0 for x in labels) for _, labels in encoded)


def test_drafts_never_admit_other_splits_or_unreviewed_text(course, tmp_path):
    out, path = tmp_path / "accepted", tmp_path / "drafts.jsonl"
    row = next(r for r in read(course / "train.jsonl") if r["skill"] == "fact_refined")
    dev = next(r for r in read(course / "dev.jsonl") if r["skill"] == "fact_refined")
    item = dict(sample_id=row["id"], response=last_reply(row) + "其余未知。")
    for invalid in (b"", encode(item) * 2, encode(dict(item, sample_id=dev["id"])),
                    encode(dict(item, response=" ")), encode(dict(item, split="test")),
                    b'{"sample_id":"a","sample_id":"b","response":"x"}\n'):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            publish_revisions(course, out, path)
        assert not out.exists()
    path.write_bytes(encode(item))
    result = publish_revisions(course, out, path)
    assert result["verdicts"] == {"review_required": 1}
    assert result["counts"] == {"reviews.jsonl": 1}
    assert result["candidates_sha256"] == sha256(path.read_bytes()).hexdigest()
    with (course / "train.jsonl").open("ab") as changed:
        changed.write(b" ")
    with pytest.raises(ValueError, match="Changed"):
        publish_revisions(course, tmp_path / "tampered", path)
