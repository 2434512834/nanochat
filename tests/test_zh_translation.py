"""Bilingual localization and review-only translation constraints."""
import random
import re

import pytest

from data.zh_skills.curriculum import SPLITS, Scenario
from data.zh_skills.translation import score, translation
from nanochat.training_routes.admission import reward_question_key


def examples(index, split="train"):
    scene = Scenario(split, index, random.Random(f"{split}/{index}"),
                     index % 4 + 1, 4, 5, 32, 1, 999)
    return translation(scene)


def test_translation_splits_and_directions():
    seen = set()
    for split in SPLITS:
        skills = set()
        for index in range(64):
            rows = examples(index, split)
            assert rows == examples(index, split)
            for row in rows:
                skills.add(row["skill"])
                rubric = row["rubric"]
                prompt, answer = [m["content"] for m in row["messages"]]
                assert prompt.endswith(rubric["source"])
                key = reward_question_key(prompt)
                assert key not in seen
                seen.add(key)
                result = score(rubric, answer)
                assert result["reward"] == result["terminology"] == result["preservation"] == 1.
                assert result["review_required"] == float(rubric["kind"] == "technical")
                assert score(rubric, row["rejected"])["reward"] < 1.
                assert score(rubric, rubric["source"])["reward"] == 0.
                for invalid in (None, "", "无" * 2049, answer + "\n附注"):
                    assert score(rubric, invalid)["reward"] == 0.
        assert skills == {"localization_zh_en", "localization_en_zh", "technical_zh_en", "technical_en_zh"}


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_localization_binds_values_to_fields(index):
    row = examples(index)[0]
    rubric = row["rubric"]
    answer = row["messages"][-1]["content"]
    assert score(rubric, answer.replace("=", "＝", 1))["format"] == 0.
    first, second = answer.splitlines()
    a, b, c = first.split("|")
    a_key, a_value = a.split("=")
    b_key, b_value = b.split("=")
    swapped = f"{a_key}={b_value}|{b_key}={a_value}|{c}\n{second}"
    result = score(rubric, swapped)
    assert result["terminology"] == 1.
    assert result["reward"] == result["preservation"] < 1.


@pytest.mark.parametrize("index", [0, 1])
def test_technical_translation_checks_each_protected_span(index):
    row = examples(index)[1]
    rubric = row["rubric"]
    answer = row["messages"][-1]["content"]
    for pattern, replacement in ((r"\{node_\d+\}", "{NODE}"), (r"`\w+`", "`renamed`"),
                                 (r"v\d+\.\d+\.\d+", "v0.0.0"), (r"\d+ [a-zA-Z/]+", "0 B"),
                                 (r"https://\S+", "https://wrong.example.org")):
        changed = re.sub(pattern, replacement, answer, count=1)
        result = score(rubric, changed)
        assert result["preservation"] < 1. and result["reward"] < 1.
    repeated = next(term for term in rubric["glossary"].values() if answer.count(term) == 2)
    inconsistent = answer.replace(repeated, "X", 1)
    result = score(rubric, inconsistent)
    assert result["preservation"] == 1. and result["terminology"] < 1.
