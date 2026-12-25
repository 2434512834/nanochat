"""Deferred tests for the opt-in window. All fixtures are local and synthetic."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nanochat.training_ops.formal_recipe import compile_window, slots, validate_order
from nanochat.training_ops.formal_window import STAGES, Window, read, select
from nanochat.training_ops.window_budget import deadline, ledger_limits, policy, projection, current_assignment
from nanochat.training_routes.budgets import integer
from scripts.formal_stages import configuration


def example(tmp_path, *, device="cpu"):
    args = SimpleNamespace(config=Path("runs/a800_6h_formal.json"), start=None, end=None, only="base",
                           skip=[], device=device, checkpoint=None, rollback=None)
    config = configuration(args)
    config["run_dir"] = str(tmp_path / "formal")
    return config


def test_registered_order_and_explicit_selection():
    assert len(STAGES) == 28
    assert select(["align", "base", "mid", "dpo", "agent_sft"], start="mid", end="dpo",
                  skip=["agent_sft"]) == ["mid", "dpo"]
    assert select(["cpt", "mid"], only="cpt") == ["cpt"]
    for enabled, kwargs in (([], {}), (["base", "base"], {}), (["sft"], {"only": "base"}),
                            (["base"], {"only": "base", "start": "base"}), (["mid"], {"skip": ["mid"]})):
        with pytest.raises(ValueError):
            select(enabled, **kwargs)


@pytest.mark.parametrize("name", ["cpu", "4060_ti", "3090", "a800"])
def test_compile_preserves_architecture_and_exact_batch(tmp_path, name):
    config = example(tmp_path, device=name)
    window = Window(config["run_dir"], config, slots(config), False)
    with window.locked():
        spec = compile_window(window)
        base = spec["stages"][1]
        assert spec["stages"][0]["mode"] == "tokenizer"
        assert integer(spec["stages"][0], "vocab-size") == 13000
        assert base["steps"] * integer(base, "total-batch-size") == config["template"]["base_input_tokens"]
        for flag in ("depth", "aspect-ratio", "head-dim"):
            assert integer(base, flag) == integer(config["cycle"]["stages"][1], flag)
        assert spec["formal_window"]["slots"] == ["base", "base-indexer"]
        spec["stages"][1]["mode"] = "distill"
        with pytest.raises(ValueError):
            validate_order(spec)
        for slot in window.slots:
            window.begin(slot, "base")
            window.finish({"fixture": True})


def test_budget_does_not_treat_policy_margins_as_measurements():
    cfg = policy(read("runs/training_budget.json"))
    assert deadline(cfg, 0, "base", {}, 0) == cfg["base_time_budget"]
    end = cfg["total_time_budget"] - cfg["shutdown_reserve"] - cfg["checkpoint_time_budget"]
    assert deadline(cfg, 0, "sft", {}, end - 1600) == end - cfg["evaluation_time_budget"]
    assert deadline(cfg, 0, "evaluation", {}, end - 30) == end
    assert projection(11, {})["remaining_tokens"] == "UNKNOWN"
    report = projection(10, dict(tokens_per_second=100, steps_per_second=2.25,
                                 effective_tokens_per_second=10, evaluation_latency=3, rollouts_per_second=1.25),
                        used={"steps": 2}, config={"max_steps": 5})
    assert report["remaining_steps"] == 3
    assert report["remaining_tokens"] == 1000
    assert report["remaining_effective_tokens"] == 100
    assert report["remaining_rollouts"] == 12
    assert report["remaining_evaluations"] == 3
    assert ledger_limits(cfg, 1000)["save_reserve_seconds"] == cfg["checkpoint_time_budget"]


@pytest.mark.parametrize("override", [
    {"max_steps": True}, {"base_time_budget": float("inf")}, {"total_time_budget": 1},
    {"checkpoint_time_budget": 0}, {"measurements": {"base": {"steps_per_second": float("nan")}}},
])
def test_invalid_limits_fail_closed(override):
    with pytest.raises(ValueError):
        policy({**read("runs/training_budget.json"), **override})


def test_failure_retains_prior_slots_and_resume_contract(tmp_path):
    cfg = example(tmp_path)
    root = cfg["run_dir"]
    with pytest.raises(RuntimeError, match="injected"):
        with Window(root, cfg, ["clean", "pack"], False).locked() as window:
            window.begin("clean", "clean")
            window.finish({"source": "fixture"})
            window.begin("pack", "pack")
            raise RuntimeError("injected")
    record = read(Path(root) / "window.json")["state"]
    assert record["remaining"] == ["pack"]
    assert record["status"] == "failed"
    with pytest.raises(ValueError):
        with Window(root, dict(cfg, changed=True), ["clean", "pack"], True).locked():
            pytest.fail("changed input admitted")
    with Window(root, cfg, ["clean", "pack"], True).locked() as window:
        assert window.completed("clean") == {"source": "fixture"}
        assert window.state["started"] == record["started"]
        window.begin("pack", "pack")
        window.finish({"batches": 1})
    assert not read(Path(root) / "window.json")["state"]["remaining"]


def test_worker_assignment_is_immutable(tmp_path, monkeypatch):
    cfg = example(tmp_path)
    monkeypatch.setenv("NANOCHAT_OPS_PLAN", "fixture")
    with Window(cfg["run_dir"], cfg, ["base"], False).locked() as window:
        folder = window.begin("base", "base")
        path = folder / "assignment.json"
        device = SimpleNamespace(type="cpu")
        worker = current_assignment(device)
        worker.complete(2, 100, 20)
        assert worker.measurements["effective_tokens_per_second"] == 10
        path.write_text(json.dumps(dict(read(path), deadline=1)), encoding="utf8")
        with pytest.raises(ValueError, match="assignment changed"):
            current_assignment(device)
        window.finish({"fixture": True})
