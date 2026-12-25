"""Deferred cases for the professional generators and their private rubrics."""
import json
import random
import re

import pytest

from data.zh_skills.curriculum import Scenario, SPLITS
from data.zh_skills.professional import requirements, score, writing
from data.zh_skills.prompt_io import dump
from nanochat.training_routes.admission import questions, reward_question_key


def scene(index, split="train"):
    rng = random.Random(f"{split}/{index}")
    return Scenario(split, index, rng, 5 if split == "ood" else index % 4 + 1, 4, 5, 40, 1, 999)


@pytest.mark.parametrize("generate", [requirements, writing])
def test_professional_splits_and_preferences(generate):
    owners = {}
    for split in SPLITS:
        skills = set()
        for index in range(64):
            rows = generate(scene(index, split))
            assert rows == generate(scene(index, split))
            for row in rows:
                skills.add(row["skill"])
                messages = row["messages"]
                assert messages[-1]["role"] == "assistant" and row["scoring"] == "rubric"
                for key in questions(messages, key=reward_question_key):
                    assert owners.setdefault(key, split) == split
                rubric = json.loads(dump(row["rubric"]))
                chosen = score(rubric, messages[-1]["content"])
                rejected = score(rubric, row["rejected"])
                assert chosen["reward"] == 1. > rejected["reward"]
                assert chosen["review_required"] == float(row["skill"] != "amendment")
                assert all(0 <= value <= 1 for item in (chosen, rejected) for value in item.values())
                for invalid in ("", " ", "无" * 2049, None):
                    assert score(rubric, invalid)["reward"] == 0
        if generate is requirements:
            assert skills == {"clarify_missing", "clarify_conflict", "prd", "amendment"}
        else:
            assert skills == {"product", "engineering", "testing", "office", "commerce",
                              "marketing", "education", "analysis", "fiction", "operations"}


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_clarify_then_write_prd(index):
    ask, prd, _ = requirements(scene(index))
    assert prd["messages"][:2] == ask["messages"]
    question = ask["messages"][-1]["content"]
    assert "？" in question and not re.search(r"\d", question)
    assert ("冲突" if index % 2 else "缺失") in question
    assert score(ask["rubric"], question + "上限取5。")["reward"] == 0
    limit = int(re.search(r"最多(\d+)", prd["messages"][-2]["content"])[1])
    story, policy, tests = prd["messages"][-1]["content"].splitlines()
    assert [int(n) for n in re.findall(r"\d+", tests)] == [limit-1, limit, limit+1]
    assert tests.count("→允许提交") == 2
    # Preserving all tokens in the wrong sections must not earn full credit.
    for bad in (f"{story}\n{tests}\n{policy}", f"{story}\n{policy}\n{tests}\n{tests}",
                f"{story}\n{policy}，另收4元\n{tests}"):
        assert score(prd["rubric"], bad)["reward"] == 0


@pytest.mark.parametrize("index", [0, 2])
def test_approved_change_is_applied_to_rules_and_tests(index):
    revision = requirements(scene(index))[-1]
    rubric = revision["rubric"]
    user = revision["messages"][-2]["content"]
    threshold = int(re.search(r"(?:最多|严格少于)(\d+)", user)[1])
    n = threshold - int("严格少于" in user)
    reply = json.loads(revision["messages"][-1]["content"])
    assert reply["上限"] == n
    assert reply["验收"] == [[n-1, "允许提交"], [n, "允许提交"], [n+1, reply["超限"]]]
    assert json.loads(revision["rejected"])["上限"] != n
    assert score(rubric, revision["rejected"])["reward"] == 0
    assert score(rubric, dump(dict(reversed(list(reply.items())))))["reward"] == 1
    duplicate = dump(reply)[:-1] + f',"上限":{n}}}'
    malformed = (duplicate, dump({**reply, "上限": True}), dump({**reply, "上限": float(n)}),
                 dump({**reply, "验收": reply["验收"][:2]}), dump({**reply, "其他": "已批准"}),
                 dump(reply).replace(f'"上限":{n}', '"上限":NaN'))
    for text in malformed:
        assert score(rubric, text)["format"] == 0
    reply["验收"][1][1] = reply["超限"]
    result = score(rubric, dump(reply))
    assert result["facts"] == 1 and 0 < result["constraints"] == result["reward"] < 1
