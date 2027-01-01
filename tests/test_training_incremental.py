"""Future isolated WSL tests for finite allocation, accounting and policy decisions."""
from collections import Counter, defaultdict

import pytest

from nanochat.training_ops.allocation import allocate, check_shares, InsufficientData
from nanochat.training_ops.curriculum import Controller, regression_guard, replay_weights
from nanochat.training_ops.recipe_sources import split_guard
from nanochat.training_ops.registry_export import export_table


def pool():
    return [dict(sample_id=str(i), content=str(i), cluster=str(i), source_id="s",
                 task=task, inputs=9, supervised=5, split="train", difficulty=0 if i == 0 else 1)
            for i, task in enumerate(["math", "dialogue", "dialogue", "dialogue"])]


def spec(policy):
    return dict(samples=4, seed=7, sources=[dict(id="s")], field="task", weight_unit="supervised",
                weights={"math": 1, "dialogue": 1}, allocation=dict(shortfall=policy, max_repeats=0))


def test_depletion_policy_never_repeats_scarce_sample():
    rows = pool()
    with pytest.raises(InsufficientData):
        allocate(rows, spec("stop"))
    order, result, amended = allocate(rows, spec("reduce"))
    assert result["status"] == "INSUFFICIENT_DATA"
    assert len(order) < 4 and allocate(rows, amended)[0] == order
    order, result, _ = allocate(rows, spec("redistribute"))
    assert sorted(order) == list(range(4)) and "math" in result["shortages"]


def test_caps_task_minimum_and_packed_input_reserve():
    cfg = spec("stop")
    cfg["allocation"].update(global_budget={"inputs": 19})
    with pytest.raises(InsufficientData):
        allocate(pool(), cfg)
    cfg = spec("redistribute")
    cfg["allocation"]["min_ratio"] = {"math": .35}
    _, allocation, cfg = allocate(pool(), cfg)
    with pytest.raises(InsufficientData):
        check_shares(dict(spec=cfg, allocation=allocation), {"task": {
            "dialogue": {"supervised": 15, "supervised_share": .75},
            "math": {"supervised": 5, "supervised_share": .25}}})


def test_dev_state_resume_whole_groups_and_no_test_replay():
    policy = dict(mode="dev", protocol="heldout", promote=.8, retreat=.4, basic_ratio=.25)
    ctl = Controller(policy)
    observation = dict(step=2, split="dev", protocol="heldout", score=.9)
    state = ctl.advance(steps=2, tokens=10, observation=observation)
    restored = Controller(policy, state)
    assert restored.state_dict()["level"] == 1
    rows = pool()
    for r in rows[1:]:
        r["group_id"] = "dialogue-group"
    assert sorted(restored.rollout_groups(rows, seed=1, budget=2)) == [[0], [1, 2, 3]]
    with pytest.raises(ValueError):
        restored.advance(steps=3, tokens=15, observation=dict(observation, split="test", step=3))
    assert restored.state_dict() == state
    with pytest.raises(ValueError):
        replay_weights(dict(enabled=True, replay_ratio=.2), {"a": dict(split="train", weight=1)},
                       {"b": dict(split="test", weight=1)})
    with pytest.raises(ValueError):
        split_guard([dict(parent_id="scene", environment_id="a")], [dict(parent_id="scene", environment_id="b")])


@pytest.mark.parametrize("mode", ["steps", "tokens", "dev"])
def test_curriculum_normalizes_saved_level_without_changing_legacy_config_binding(mode):
    from nanochat.local_recipe import digest

    config = dict(mode=mode, initial_level="1", basic_level="0", thresholds=[2],
                  protocol="heldout", promote=.8, retreat=.4)
    state = dict(Controller(config).state_dict(), level="1", config_sha256=digest(config))
    controller = Controller(config, state)
    assert controller.eligible({"difficulty": "1"})
    result = controller.advance(steps=2, tokens=4,
                                observation=dict(step=2, split="dev", protocol="heldout", score=.9))
    assert result["level"] == 2
    assert Controller(controller.config, result).state_dict() == result
    assert result["config_sha256"] == digest(controller.config)
    assert config["initial_level"] == "1"


def test_guard_retains_candidate():
    cfg = dict(enabled=True, protected_tasks=["copy", "math"], max_regression=.02,
               min_improvement=.01, promotion_rule="any", rollback_rule="previous")
    original = dict(checkpoint_id="a", scores=dict(copy=.8, math=.2), split="dev",
                    protocol="p", suite_sha256="s")
    new = dict(original, checkpoint_id="b", scores=dict(copy=.69, math=.4))
    decision = regression_guard(cfg, original, new)
    assert decision["selected_checkpoint"] == "a" and decision["retain"] and decision["stop"]
    with pytest.raises(ValueError):
        regression_guard(cfg, original, dict(new, split="test"))


def test_packed_diagnostic_counts_eos_separately():
    import torch
    from eval.task_supervision import collect, summarize
    from nanochat.reasoning.protocol import REGION_IDS
    stats = defaultdict(Counter)
    profile = [dict(task="copy", batch=0, start=0, end=3, cropped=False, agent=None,
                    regions=[REGION_IDS["ignore"], REGION_IDS["general"], REGION_IDS["end"]])]
    y = torch.tensor([[-1, 4, 5]])
    collect(stats, profile, [(0, 1, 2)], y, torch.tensor([[0., 2., .5]]), y.eq(4), y.eq(5), y.eq(5), None, 8)
    row = summarize([{}, stats])["copy"]
    assert row["content_loss"] == 2 and row["eos_loss"] == .5
    assert row["eos_accuracy"] == 1 and row["content_accuracy"] == row["sequence_exact_match"] == 0
    assert row["masked_tokens"] == row["short_answer_tokens"] == 1


@pytest.mark.parametrize("suffix", ["csv", "json", "jsonl", "md"])
def test_registry_does_not_overwrite(tmp_path, suffix):
    out = tmp_path / ("summary." + suffix)
    row = dict(run_id="r", stage="sft", metrics={}, configuration=dict(max_seq_len=128))
    export_table([row], out)
    with pytest.raises(FileExistsError):
        export_table([row], out)
