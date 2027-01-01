"""Deferred tests for the opt-in window. All fixtures are local and synthetic."""
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_checkpoint_manager import make_tokenizer, small_config
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT
from nanochat.training_ops.formal_recipe import compile_window, slots, validate_order
from nanochat.training_ops import formal_window
from nanochat.training_ops.formal_window import STAGES, Window, read, select
from nanochat.training_ops.window_budget import deadline, ledger_limits, policy, projection, current_assignment
from nanochat.training_routes.budgets import integer
from scripts import formal_stages
from scripts.formal_stages import configuration
from scripts.training_cycle import stage_tag


def example(tmp_path, *, device="cpu", micro=None, backend=None, resume=False, template=None):
    path = tmp_path / "example.json"
    config = read("configs/training/a800_6h_formal.json")
    config["run_dir"] = str(tmp_path / "formal")
    if template is not None:
        target = tmp_path / "template.json"
        target.write_text(json.dumps(template), encoding="utf8")
        config["template"] = str(target)
    path.write_text(json.dumps(config), encoding="utf8")
    return configuration(SimpleNamespace(config=path, start=None, end=None, only="base", skip=[],
                         device=device, checkpoint=None, rollback=None, resume=resume,
                         base_microbatch=micro, full_sequence_backend=backend))


def test_registered_order_and_explicit_selection():
    from nanochat.training_ops.formal_registry import FORMAL_ORDER

    assert len(STAGES) == 30
    assert select(list(reversed(FORMAL_ORDER))) == list(FORMAL_ORDER)
    assert select(["align", "base", "mid", "dpo", "agent_sft"], start="mid", end="dpo",
                  skip=["agent_sft"]) == ["mid", "align", "dpo"]
    assert select(["cpt", "mid"], only="cpt") == ["cpt"]
    for enabled, kwargs in (([], {}), (["base", "base"], {}), (["sft"], {"only": "base"}),
                            (["base"], {"only": "base", "start": "base"}), (["mid"], {"skip": ["mid"]}),
                            (["joint", "align"], {})):
        with pytest.raises(ValueError):
            select(enabled, **kwargs)


def test_compile_nine_stages_with_distinct_checkpoint_contracts(tmp_path):
    from nanochat.training_ops.formal_registry import FORMAL_ORDER

    config = example(tmp_path)
    config["selected"] = list(FORMAL_ORDER)
    config["operations"].pop("sft")
    target = 4096
    config["native"]["context"] = dict(config["native"]["cpt"], args=[
        *config["native"]["cpt"]["args"], f"--extend-context-to={target}", f"--max-seq-len={target}"])
    with Window(config["run_dir"], config, slots(config), False).locked() as window:
        spec = compile_window(window)
        records = {s["mode"]: s for s in spec["stages"]}
        assert [s["mode"] for s in spec["stages"] if "stage_contract" in s] == list(FORMAL_ORDER)
        assert records["cpt"]["stage_contract"]["output_checkpoint_family"] == "cpt"
        assert records["context"]["stage_contract"]["output_checkpoint_family"] == "cpt"
        assert records["context"]["stage_contract"]["objective_type"] != records["cpt"]["stage_contract"]["objective_type"]
        assert integer(records["sft"], "max-seq-len") == target
        assert records["cold_start"]["stage_contract"]["output_checkpoint_family"] == "distill"
        assert records["cold_start"]["stage_contract"]["required_predecessors"] == ["sft"]
        assert records["rlvr"]["stage_contract"]["objective_type"] != records["joint"]["stage_contract"]["objective_type"]
        for slot in window.slots:
            window.begin(slot, slot.split("-")[0])
            window.finish({"validated": True})


def test_production_profile_checks_order_parent_and_missing_assets(tmp_path):
    config = read("configs/training/nine_stage_formal.example.json")
    target = tmp_path / "profile.json"
    config["run_dir"] = str(tmp_path / "run")
    target.write_text(json.dumps(config), encoding="utf8")
    with pytest.raises(ValueError, match=r"native\.distill.*native\.dpo.*tokenizer\.sha256"
                                         r".*isolation_reports\.base.*isolation_reports\.sft"):
        formal_stages.main(["--run", "--config", str(target)])
    assert not Path(config["run_dir"]).exists()
    with pytest.raises(ValueError, match="cannot omit"):
        formal_stages.main(["--run", "--config", str(target), "--skip", "context"])
    with pytest.raises(ValueError, match="requires promoted sft"):
        formal_stages.production_selection(dict(config, selected=["cold_start"], source={"mode": "distill"}))


def test_require_committed_promotion_for_window_import(tmp_path):
    from nanochat.cycle_manifest import CycleManifest
    from scripts.training_cycle import publish

    source = tmp_path / "base_checkpoints" / "stage1"
    tok = make_tokenizer()
    cfg = small_config(tok)
    model = GPT(cfg)
    model.init_weights()
    save_checkpoint(source, 1, model.state_dict(), None, {"model_config": asdict(cfg)}, tokenizer=tok)
    metadata = source / "meta_000001.json"
    record = dict(mode="base", family="base", dir=str(source), step=1, checkpoint_id=read(metadata)["checkpoint_id"])
    plan = tmp_path / "plan.json"
    decision = tmp_path / "decision-1.json"
    publish(plan, {"stages": [{"mode": "tokenizer"}, {"mode": "base"}]})
    publish(decision, dict(candidate=record, passed=True, parent=None))
    with pytest.raises(ValueError, match="no committed lifecycle journal"):
        formal_window.approved_source(decision)
    journal = CycleManifest(tmp_path, plan, publish)
    with journal.attempt(existing_plan=False):
        journal.start(1, "base", {})
        with pytest.raises(ValueError, match="no committed passing promotion"):
            formal_window.approved_source(decision)
        with pytest.raises(ValueError, match="completed passing evaluation"):
            journal.commit(1)
        journal.commit(1, artifacts=[decision], checkpoint={k: record[k] for k in ("dir", "step", "checkpoint_id")},
                       evaluation={"status": "completed", "passed": True})
        with pytest.raises(ValueError, match="Invalid start transition"):
            journal.start(1, "base", {})
    assert formal_window.approved_source(metadata) == record
    publish(decision, dict(candidate=record, passed=True, parent={"changed": True}))
    with pytest.raises(ValueError, match="Committed cycle artifact changed"):
        formal_window.approved_source(decision)


@pytest.mark.parametrize("family", ["rlvr", "sft"])
def test_formal_imported_sft_parent_uses_distinct_checkpoint(tmp_path, family):
    tok = make_tokenizer()
    config = small_config(tok)
    model = GPT(config)
    model.init_weights()
    source_dir = tmp_path / "external" / "source"
    save_checkpoint(source_dir, 3, model.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tok)
    source = {"family": family, "dir": str(source_dir), "step": 3,
              "checkpoint_id": json.loads((source_dir / "meta_000003.json").read_text())["checkpoint_id"]}
    bound = formal_window.bind_sft_parent(tmp_path / "run", source)
    assert bound["dir"] != source["dir"]
    assert bound["family"] == family
    assert formal_window.candidate(bound)["checkpoint_id"] == source["checkpoint_id"]
    assert (Path(bound["dir"]) / "model_000003.pt").read_bytes() == (source_dir / "model_000003.pt").read_bytes()
    assert (Path(bound["dir"]) / "config.json").exists()
    tag = stage_tag("sft", bound, 1)
    assert tag == ("stage1" if family == "sft" else "imported-parent")
    assert tmp_path / "run" / "chatsft_checkpoints" / tag != Path(bound["dir"])

    second_dir = tmp_path / "external" / "second"
    save_checkpoint(second_dir, 3, model.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tok)
    stale = dict(source, dir=str(second_dir),
                 checkpoint_id=json.loads((second_dir / "meta_000003.json").read_text())["checkpoint_id"])
    with pytest.raises(ValueError, match="Checkpoint no longer matches"):
        formal_window.bind_sft_parent(tmp_path / "run", stale)


def test_formal_imported_sft_parent_rejects_unsupported_family(tmp_path):
    with pytest.raises(ValueError, match="General SFT needs"):
        formal_window.bind_sft_parent(tmp_path, {"family": "rl"})


@pytest.mark.parametrize("name", ["cpu", "4060_ti", "3090", "a800", "a100"])
def test_compile_preserves_architecture_and_exact_batch(tmp_path, name):
    config = example(tmp_path, device=name)
    window = Window(config["run_dir"], config, slots(config), False)
    with window.locked():
        spec = compile_window(window)
        base = spec["stages"][1]
        assert spec["stages"][0]["mode"] == "tokenizer"
        assert integer(spec["stages"][0], "vocab-size") == 13000
        assert integer(base, "device-batch-size") == 1
        backends = [a for a in base["args"] if a.startswith("--full-sequence-backend")]
        assert backends == (["--full-sequence-backend=torch"] if name in ("a800", "a100") else [])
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


def test_ampere_cli_only_changes_base(monkeypatch, tmp_path):
    def check(config, resume, argv):
        config["run_dir"] = str(tmp_path)
        config["operations"].pop("sft")
        with Window(tmp_path, config, slots(config), resume).locked() as window:
            spec = compile_window(window)
            _, base, indexer, sft = spec["stages"]
            assert integer(base, "device-batch-size") == 2
            assert integer(base, "total-batch-size") == 262144
            assert integer(base, "max-seq-len") == 2048
            assert "--full-sequence-backend=standard" in base["args"]
            assert integer(sft, "device-batch-size") == 1
            assert not any("full-sequence-backend" in a for a in sft["args"])
            assert indexer["mode"] == "indexer"
            for slot in window.slots:
                window.begin(slot, "base")
                window.finish({"fixture": True})

    monkeypatch.setattr(formal_stages, "run", check)
    formal_stages.main(["--config", "configs/training/a800_6h_formal.json", "--run", "--device", "a100",
                        "--start", "base", "--end", "sft", "--skip", "mid",
                        "--base-microbatch=2", "--full-sequence-backend=standard"])


def test_ampere_override_boundaries(tmp_path):
    with pytest.raises(ValueError, match="A100/A800"):
        example(tmp_path, device="3090", backend="torch")
    with pytest.raises(ValueError, match="positive"):
        example(tmp_path, device="a100", micro=0)
    template = read("configs/training/d32_formal.json")
    template["base_options"]["attention"] = "gqa-4"
    assert "full_sequence_backend" not in example(tmp_path, device="a100", template=template)
    with pytest.raises(ValueError, match="DSA"):
        example(tmp_path, device="a100", backend="torch", template=template)
    for micro, accum, message in ((3, 128, "multiple"), (2, 64, "Global batch")):
        config = example(tmp_path, device="a800", micro=micro)
        config["template"]["devices"]["a800"]["gradient_accumulation"] = accum
        with pytest.raises(ValueError, match=message):
            with Window(tmp_path / str(micro), config, slots(config), False).locked() as window:
                compile_window(window)


@pytest.mark.parametrize("legacy", [False, True])
def test_ampere_resume_preserves_backend_and_window_identity(tmp_path, legacy):
    config = example(tmp_path, device="a800")
    if legacy:
        config["template"]["devices"].pop("a100")
        config.pop("full_sequence_backend")
    root = config["run_dir"]
    with pytest.raises(RuntimeError, match="interrupted"):
        with Window(root, config, slots(config), False).locked() as window:
            plan = compile_window(window)
            raise RuntimeError("interrupted")
    changed = example(tmp_path, device="a800", micro=2, resume=True)
    with pytest.raises(ValueError, match="inputs changed"):
        with Window(root, changed, slots(changed), True).locked():
            pytest.fail("microbatch drift admitted")
    restored = example(tmp_path, device="a800", resume=True)
    with Window(root, restored, slots(restored), True).locked() as window:
        assert compile_window(window) == plan
        for slot in window.slots:
            window.begin(slot, "base")
            window.finish({"fixture": True})


def test_budget_does_not_treat_policy_margins_as_measurements():
    cfg = policy(read("configs/training/training_budget.json"))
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
        policy({**read("configs/training/training_budget.json"), **override})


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


@pytest.mark.parametrize("slot", ["clean", "classify", "dedup"])
@pytest.mark.parametrize("change", ["overwrite", "remove", "extra", "link", "legacy"])
def test_directory_reuse_binds_nested_files(tmp_path, slot, change):
    product = tmp_path / "product"
    (product / "rows").mkdir(parents=True)
    sample = product / "rows" / "part"
    sample.write_bytes(b"original")
    manifest = product / "manifest.json"
    manifest.write_text("{}")
    record = dict(path=str(product), directory_sha256=formal_stages._directory_binding(product),
                  manifest_sha256=formal_stages.sha256_file(manifest))
    window = SimpleNamespace(config={}, completed=lambda key: record)
    formal_stages.data_action(window, slot)
    if change == "overwrite":
        sample.write_bytes(b"modified")
    elif change == "remove":
        sample.unlink()
    elif change == "extra":
        (product / "extra").write_bytes(b"")
    elif change == "link":
        (product / "alias").symlink_to(sample)
    else:
        del record["directory_sha256"]
    with pytest.raises(ValueError, match="artifacts changed|Unexpected stage output"):
        formal_stages.data_action(window, slot)


@pytest.mark.parametrize("bad", [0, -1, True, "16"])
def test_invalid_inference_budget_rejected_before_launch(tmp_path, bad):
    config = read("configs/training/a800_6h_formal.json")
    config["actions"]["infer"]["max_new_tokens"] = bad
    path = tmp_path / "window.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="infer.max_new_tokens"):
        formal_stages.main(["--run", "--config", str(path), "--only", "infer"])
