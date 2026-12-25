"""Production eligibility, effective switches and literal decoding boundaries."""
import json
from argparse import Namespace

import pytest

from data.zh_skills.evaluate import prediction_mode
from data.zh_skills.prompt_io import digest, prompts
from nanochat.gpu_profiles import detect, moe, policy
from nanochat.model_eligibility import EXCLUDED_IDS, require_eligible
from scripts.training_cycle import _best_candidate


@pytest.mark.parametrize("card", ["a100", "a800"])
def test_ampere_dense_defaults_and_no_probe(card):
    profile = detect.lookup(card)
    args, switches = policy.resolve(Namespace(), profile, 0)
    assert set(switches.values()) == {"off"}
    model = Namespace(config=Namespace(experts=0))  # no modules() available
    assert moe.configure(model, args, profile, None, False)["expert_layers"] == 0
    args, _ = policy.resolve(Namespace(grouped_gemm="off"), profile, 4)
    assert args.tune_gemm == args.moe_fusion == "off"
    with pytest.raises(ValueError, match="requires"):
        policy.resolve(Namespace(grouped_gemm="off", tune_gemm="on"), profile, 4)


def test_resume_switches_before_new_defaults():
    saved = {"gpu_optimization": {"switches": {"fused_ce": "on"}}, "compile_graph_model": False}
    args = Namespace(fused_ce=None)
    policy.restore_switches(args, saved, lambda _: False)
    assert policy.resolve(args, detect.lookup("a800"), 0)[0].fused_ce == "on"
    with pytest.raises(ValueError, match="conflicts"):
        policy.restore_switches(Namespace(fused_ce="off"), saved, lambda _: True)
    with pytest.raises(ValueError, match="conflicts"):
        policy.restore_switches(Namespace(compile_graph_model=True), saved, lambda _: True)


@pytest.mark.parametrize("uid", sorted(EXCLUDED_IDS))
def test_failed_checkpoint_cannot_win_by_score_or_fallback(uid):
    good = dict(checkpoint_id="another", mean=0.)
    bad = dict(checkpoint_id=uid, mean=1.)
    with pytest.raises(ValueError):
        require_eligible(bad)
    assert _best_candidate([good, bad]) is good
    with pytest.raises(ValueError):
        _best_candidate([dict(bad, stage_promotion=True)])


def test_no_gold_files_required(tmp_path):
    name = "router_prompts/test.jsonl"
    path = tmp_path / name
    path.parent.mkdir()
    q = dict(task_id="a", messages=[dict(role="user", content="abc")])
    for row in (q, dict(q, expected_output="abc")):
        path.write_text(json.dumps(row))
        (tmp_path / "manifest.json").write_text(json.dumps({"files": {name: digest(path.read_bytes())}}))
        if row is q:
            assert prompts(tmp_path, "test", True) == [q]
        else:
            with pytest.raises(ValueError):
                prompts(tmp_path, "test", True)


def test_cannot_mix_modes():
    pure = dict(mode="pure_llm", output="", task_id="x", finished=True)
    assert prediction_mode({"x": pure}) == "pure_llm"
    assert prediction_mode({"x": {"output": "1"}}) == "unattributed"
    for other in (dict(pure, corrected=False), dict(pure, plan=[]), dict(pure, mode="tool")):
        with pytest.raises(ValueError):
            prediction_mode({"x": pure, "y": other})

