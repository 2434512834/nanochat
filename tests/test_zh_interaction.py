import random

from data.zh_skills.curriculum import SPLITS, Scenario
from data.zh_skills.interaction import dialogue, score


def test_preference_switch_and_followups():
    prompts = {}
    kinds = set()
    for split in SPLITS:
        for i in range(12):
            scene = Scenario(split, i, random.Random(f"{split}-{i}"), 3, 4, 5, 32, 1, 999)
            listen, switch, follow = dialogue(scene)
            kinds.add(follow["skill"])
            assert listen["messages"] == switch["messages"][:2]
            assert score(switch["rubric"], switch["messages"][-1]["content"] + "\n3. 再改。")["reward"] == 0
            assert score(listen["rubric"], listen["messages"][-1]["content"] + "你应该再改。")["reward"] == 0
            for row in (listen, switch, follow):
                for msg in row["messages"][::2]:
                    assert prompts.setdefault(msg["content"], split) == split
                result = score(row["rubric"], row["messages"][-1]["content"])
                assert result["reward"] == result["review_required"] == 1
                for wrong in (row["rejected"], "", None):
                    assert score(row["rubric"], wrong)["reward"] == 0
    assert kinds == {"small_talk", "clarify", "resume_topic", "adapt_feedback", "resolved", "unresolved"}
