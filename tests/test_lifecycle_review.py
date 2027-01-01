import json
import pytest

from eval.faithfulness_review import DIMENSIONS, prepare, summarize
from nanochat.training_routes.budgets import compile_budgets
from scripts.launch_text import main


@pytest.mark.parametrize("family", ["a100", "a800"])
def test_sm80_default_stays_eager(family):
    from nanochat.gpu_profiles.ampere_sm80 import profile
    from nanochat.gpu_profiles.policy import resolve
    from scripts.training_cli import base_parser
    args = base_parser().parse_args(["--device-batch-size=2"])
    _, switches = resolve(args, profile(family), 4)
    assert {switches[k] for k in ("cuda_graph", "compile_projection", "compile_rmsnorm")} == {"off"}


def test_blind_review_does_not_score_keywords_or_accept_changed_predictions():
    question = "奶奶最爱吃自家院子里种的甜葡萄。"
    item = dict(id="1", prompt_messages=[dict(role="user", content=question)],
                answer="奶奶最爱自家种的甜葡萄。", completion="我喜欢吃葡萄。")
    report = dict(model=dict(checkpoint_id="private"), items=[item],
                  protocol=dict(checkpoint_id="private", protocol_sha256="same"))
    rows, mapping = prepare([report])
    assert "private" not in json.dumps(rows)
    with pytest.raises(ValueError):
        summarize(rows, mapping)
    rows[0]["ratings"].update(subject=True, predicate=True, core_fact=True, factually_correct=False)
    result = summarize(rows, mapping)["private"]
    assert result["factually_correct"]["rate"] == 0 and result["subject"]["rate"] == 1
    assert result["quantity"]["rate"] is None and len(DIMENSIONS) == 8
    rows[0]["response"] = item["answer"]
    with pytest.raises(ValueError, match="changed"):
        summarize(rows, mapping)


def test_stage_budget_resolves_existing_cli(capsys):
    main(["a800", "--no-teacher", "--dry-run", "--mid-budget", "configs/training/mid_coverage.example.json",
          "--stage-budgets", "configs/training/stage_budgets.example.json"])
    summary = json.loads(capsys.readouterr().out)
    assert summary["mid_budget_error"] is None
    by_mode = {s["mode"]:s for s in summary["stages"]}
    assert by_mode["joint"]["initial_trajectories"] == 16000
    assert by_mode["joint"]["min_active_trajectories"] == 8000
    assert by_mode["sft"]["steps"] == 500
    assert by_mode["base"]["steps"] == 131072
    assert by_mode["agent"]["initial_trajectories"] == 80


def test_stage_budget_rounding_and_nonmutation():
    stages = [dict(mode="base", steps=1, args=["--total-batch-size", "24"]),
              dict(mode="rlvr", steps=1, processes=2, args=["--group-size=2"])]
    updated = compile_budgets(stages, dict(base=dict(input_tokens=96), rlvr=dict(initial_trajectories=16)))
    assert [s["steps"] for s in updated] == [4, 4]
    assert [s["steps"] for s in stages] == [1, 1]
    for plan in (dict(base=dict(input_tokens=97)), dict(rlvr=dict(initial_trajectories=5)),
                 dict(rlvr=dict(min_active_trajectories=5)), dict(sft=dict(updates=1)),
                 dict(base=dict(updates=True)), dict(base=dict(foo=3))):
        with pytest.raises(ValueError):
            compile_budgets(stages, plan)
