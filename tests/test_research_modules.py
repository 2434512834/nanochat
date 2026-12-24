"""Independent axes, estimate parity, and guardrails on reusable ablation results."""
import copy
import json
from pathlib import Path

import pytest

from scripts import launch_text
from scripts.research_modules import components, module_results, verify_module_schedule
from scripts.scaling_law import plan
from scripts.training_cli import base_parser

RECIPE = Path("runs/research_modules.json")


def recipe():
    return json.loads(RECIPE.read_bytes())


def test_one_module_at_a_time(tmp_path, capsys):
    spec = recipe()
    variants = components(spec)
    assert len(variants) == 17
    jobs = dict(plan(spec, True))
    assert len(jobs) == 51
    for name, args in jobs.items():
        choice, seed = name.rsplit("-seed", 1)
        resolved = base_parser().parse_args(args)
        assert resolved.model_seed == resolved.data_shuffle_seed == int(seed)
        assert resolved.total_batch_size == spec["base"]["total-batch-size"]
        if choice == "baseline":
            continue
        axis = choice.split("__", 1)[0]
        from scripts.research_modules import FIELDS
        keys = set(variants["baseline"]) | set(variants[choice])
        assert {k for k in keys if variants[choice].get(k) != variants["baseline"].get(k)} <= FIELDS[axis]
    dest = tmp_path / "unused"
    launch_text.main(["a800", "ablation", str(RECIPE), "--only", "attention", "--only", "ffn",
                      "--output", str(dest), "--estimate"])
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 27 and not dest.exists()
    assert rows["attention__gdn-seed42"]["layout"]["layers"] == {"GatedDeltaNet": 4}
    assert rows["attention__hybrid-seed42"]["layout"]["layers"] == {"GatedDeltaNet": 3, "QwenSparseAttention": 1}
    assert rows["ffn__geglu-seed42"]["params"] == rows["baseline-seed42"]["params"]


def test_replace_drops_inapplicable_arguments():
    spec = recipe()
    spec["modules"]["attention"] = {"baseline": {"attention": "dsa", "dsa-top-k": 32},
                                     "plain": {"attention": "mha"}}
    spec["modules"]["experts"] = {
        "baseline": {"experts": 4, "expert-top-k": 2, "shared-expert": True},
        "dense": {"model-type": "dense"},
    }
    variants = components(spec)
    assert "dsa-top-k" not in variants["attention__plain"]
    assert "shared-expert" not in variants["experts__dense"]
    assert "experts" not in variants["experts__dense"]
    assert variants["experts__dense"]["dsa-top-k"] == 32
    assert variants["attention__plain"]["shared-expert"] is True


def test_explicit_false_survives_planning():
    spec = dict(recipe(), only=["optimizer"], seeds=[42])
    spec["base"].update({"independent-documents": False, "reset-document-positions": False,
                         "prefetch": False, "strict-fp32": False})
    for _, flags in plan(spec, True):
        parsed = base_parser().parse_args(flags)
        assert parsed.independent_documents is parsed.reset_document_positions is parsed.prefetch is False
        assert "--strict-fp32" not in flags and parsed.strict_fp32 is False
    spec["base"]["no-independent-documents"] = True
    with pytest.raises(ValueError, match="Conflicting"):
        list(plan(spec, True))
    del spec["base"]["no-independent-documents"]
    spec["base"]["matrix-lr"] = False
    with pytest.raises(ValueError, match="boolean"):
        list(plan(spec, True))


@pytest.mark.parametrize("change", [{"base": []}, {"seeds": []}, {"vocab_size": True}, {"vocab_size": 0}])
def test_malformed_module_input_has_no_side_effects(change, tmp_path):
    path, dest = tmp_path / "recipe.json", tmp_path / "results"
    path.write_text(json.dumps(recipe() | change))
    with pytest.raises(SystemExit):
        launch_text.main(["a800", "ablation", str(path), "--estimate", "--output", str(dest)])
    assert not dest.exists()


def test_moe_cannot_silently_replace_zero_experts_with_eight():
    spec = recipe()
    spec["modules"]["experts"]["top2"]["experts"] = 0
    with pytest.raises(ValueError, match="positive expert count"):
        list(plan(spec, True))


@pytest.mark.parametrize("option", ["dataset-path", "total-batch-size", "attention", "model-seed", "router-balance"])
def test_cross_axis_and_budget_edits_rejected(option):
    spec = recipe()
    spec["modules"]["ffn"]["new"] = {option: 4}
    with pytest.raises(ValueError, match="cannot change"):
        list(plan(spec, True))


def test_invalid_or_identical_layouts_fail_before_output(tmp_path):
    for change in ({"attention": "mha", "dsa-top-k": 8}, {"attention": "gqa-2"},
                   {"attention": "gdn", "qsa-budget": 8}):
        spec = recipe()
        spec["modules"]["attention"]["bad"] = change
        path = tmp_path / "recipe.json"
        path.write_text(json.dumps(spec))
        dest = tmp_path / "results"
        with pytest.raises(ValueError):
            launch_text.main(["a100", "ablation", str(path), "--output", str(dest), "--only", "attention"])
        assert not dest.exists()
    for only in (["invalid"], ["ffn", "ffn"], []):
        with pytest.raises(ValueError):
            components(dict(spec, only=only))


@pytest.mark.parametrize("axis,change", [
    ("attention", {"attention": "gqa-2", "short-window": 64}),
    ("attention", {"attention": "gqa-2", "window-pattern": "LLLS", "short-window": 64}),
    ("position", {"rope-mode": "linear"}),
    ("position", {"rope-mode": "ntk", "rope-factor": 1.0}),
])
def test_inactive_settings_do_not_create_new_trials(axis, change, tmp_path):
    spec = dict(recipe(), seeds=[42])
    spec["modules"][axis] = {"baseline": spec["modules"][axis]["baseline"], "noop": change}
    path, dest = tmp_path / "recipe.json", tmp_path / "results"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="identical effective settings"):
        launch_text.main(["a100", "ablation", str(path), "--output", str(dest), "--only", axis, "--estimate"])
    assert not dest.exists()


def test_effective_windows_scaling_and_optimizer_are_distinct(tmp_path, capsys):
    spec = dict(recipe(), seeds=[42])
    spec["modules"]["attention"] = {"baseline": {"attention": "gqa-2"},
                                    "short": {"attention": "gqa-2", "window-pattern": "S", "short-window": 64}}
    spec["modules"]["position"] = {"baseline": {"rope-mode": "native"},
                                   "linear": {"rope-mode": "linear", "rope-factor": 2.0}}
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(spec))
    launch_text.main(["a100", "ablation", str(path), "--output", str(tmp_path / "unused"),
                      "--only", "attention", "--only", "position", "--only", "optimizer", "--estimate"])
    rows = json.loads(capsys.readouterr().out)
    assert rows["attention__short-seed42"]["layout"]["window_sizes"] == [[64, 0]] * 3 + [[512, 0]]
    assert rows["position__linear-seed42"]["layout"]["rope_factor"] == 2.0
    assert rows["optimizer__adamw-seed42"]["layout"]["matrix_optimizer"] == "adamw"


@pytest.mark.parametrize("length", [12288, 131072, 1048576])
def test_native_long_context_planning(length, tmp_path, capsys):
    spec = recipe()
    spec["base"].update({"max-seq-len": length, "total-batch-size": length, "eval-tokens": length})
    spec["modules"]["position"]["baseline"]["position"] = {"initial_max_position": 4096}
    spec["seeds"] = [42]
    path = tmp_path / "native.json"
    path.write_text(json.dumps(spec))
    launch_text.main(["a800", "ablation", str(path), "--only", "ffn", "--estimate",
                      "--output", str(tmp_path / "unused")])
    rows = json.loads(capsys.readouterr().out)
    for row in rows.values():
        assert row["layout"]["context"] == row["layout"]["rotary_capacity"] == length
        assert row["layout"]["rotary_initial_positions"] == 4096
        assert row["tokens"] == length * spec["base"]["num-iterations"]


@pytest.mark.parametrize("choice", ["baseline", "optimizer__adamw"])
def test_checkpoint_controls_use_effective_decay_and_reject_resume_drift(choice):
    spec = dict(recipe(), only=["optimizer"], seeds=[42])
    spec["base"]["weight-decay"] = 0.28
    args = base_parser().parse_args(dict(plan(spec, True))[f"{choice}-seed42"])
    key = f"effective_{args.matrix_optimizer}_decay"
    schedule = dict(matrix_optimizer=args.matrix_optimizer, warmup_steps=args.warmup_steps,
                    warmdown_ratio=args.warmdown_ratio, final_lr_frac=args.final_lr_frac, weight_decay_scaled=1.5)
    meta = dict(user_config=vars(args), training_schedule=schedule,
                training_policy=dict(independent_documents=True, reset_document_positions=True))
    for invalid in (None, -1, float("nan"), float("inf"), True):
        schedule[key] = invalid
        with pytest.raises(ValueError, match="effective matrix decay"):
            verify_module_schedule({}, meta, args)
    schedule[key] = 0.125
    row = {}
    assert verify_module_schedule(row, meta, args) == row["effective_matrix_decay"] == 0.125
    with pytest.raises(ValueError, match="Saved trial"):
        verify_module_schedule(dict(row, effective_matrix_decay=0.25), meta, args)
    for field in ("warmup_steps", "warmdown_ratio", "final_lr_frac"):
        changed = copy.deepcopy(meta)
        changed["training_schedule"][field] += 1
        with pytest.raises(ValueError, match=field):
            verify_module_schedule(row, changed, args)
    meta["training_policy"]["independent_documents"] = False
    with pytest.raises(ValueError, match="independent_documents"):
        verify_module_schedule(row, meta, args)


def test_paired_deltas_expose_unequal_cost_and_reject_data_drift():
    spec = dict(recipe(), only=["optimizer"], seeds=[42])
    baseline = dict(steps=10, supervised_tokens=1250, tokens=1280, params=20, active_matmul_params=12,
                    estimated_flops=10000, bpb=1.25, train_dataset_signature="a", tokenizer_sha256="b",
                    validation_data_fingerprint="c", validation_scored_bytes=500, effective_matrix_decay=0.0)
    rows = {"baseline-seed42": baseline, "optimizer__adamw-seed42": dict(baseline, bpb=1., params=21)}
    result = module_results(rows, spec)["optimizer__adamw"]
    assert result["by_seed"]["42"]["bpb"] == -.25
    assert not result["equal_parameter_count"]
    for key in ("supervised_tokens", "validation_data_fingerprint", "train_dataset_signature", "tokenizer_sha256",
                "effective_matrix_decay"):
        changed = copy.deepcopy(rows)
        changed["baseline-seed42"][key] = None
        with pytest.raises(ValueError, match=key):
            module_results(changed, spec)
