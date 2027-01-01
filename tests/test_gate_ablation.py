import copy
import json
import sys
from pathlib import Path

import pytest

from nanochat.model_config import bind_model_config
from scripts.model_scale import preview_model
from scripts.scaling_law import _verify_matched_trial, analysis, main, plan
from scripts.training_cli import base_parser


RECIPE = Path("configs/training/gate_ablation.json")


def test_gate_estimate_entrypoint(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["scripts.ablation", str(RECIPE), "--output", str(tmp_path), "--estimate"])
    main(ablation=True)
    estimates = json.loads(capsys.readouterr().out)
    assert len(estimates) == 18
    for seed in (42, 137, 2026):
        baseline = estimates[f"baseline-seed{seed}"]
        assert (baseline["depth"], baseline["width"], baseline["heads"]) == (6, 768, 12)
        assert baseline["steps"] == 1000 and baseline["tokens"] == 8_192_000
        for variant in ("B_swiglu", "C_relu2_gate", "D_swiglu_gate"):
            assert estimates[f"{variant}-seed{seed}"] == baseline
        larger = estimates[f"E_swiglu_add_gate-seed{seed}"]
        assert larger == estimates[f"F_swiglu_wider-seed{seed}"]
        extra = 6 * 768**2
        for field in ("params", "active_matmul_params"):
            assert larger[field] - baseline[field] == extra
        assert larger["estimated_flops"] - baseline["estimated_flops"] == 6 * extra * baseline["tokens"]


@pytest.mark.parametrize("pair", [["baseline"], ["baseline", "baseline"], ["B_swiglu", "unknown"]])
def test_invalid_pair_rejected_before_training(pair):
    spec = json.loads(RECIPE.read_bytes())
    spec["matched_pairs"] = {"invalid": pair}
    with pytest.raises(ValueError, match="candidate, reference"):
        list(plan(spec, True))


def test_prespecified_paired_differences_and_controls():
    spec = json.loads(RECIPE.read_bytes())
    rows = {name: dict(tokens=8192, supervised_tokens=8000, steps=1, params=30,
                       active_matmul_params=20, estimated_flops=1000, bpb=2.0)
            for name, _ in plan(spec, True)}
    for seed, score in zip(spec["seeds"], [1.25, 1.5, 1.75], strict=True):
        rows[f"E_swiglu_add_gate-seed{seed}"]["bpb"] = score
        rows[f"F_swiglu_wider-seed{seed}"]["bpb"] = 1.75
    report = analysis(rows, spec, True)
    assert report["matched_delta_bpb"]["E_minus_F"] == dict(
        candidate="E_swiglu_add_gate", reference="F_swiglu_wider",
        by_seed={"42": -0.5, "137": -0.25, "2026": 0.0}, mean=-0.25, stdev=0.25,
    )
    assert report["paired_delta_bpb"]["42"]["E_swiglu_add_gate"] == -0.75
    assert report["matched_delta_bpb"]["D_minus_B"]["mean"] == 0.0
    for field in ("params", "active_matmul_params", "estimated_flops", "supervised_tokens"):
        changed = copy.deepcopy(rows)
        changed["E_swiglu_add_gate-seed42"][field] += 1
        with pytest.raises(ValueError, match=field):
            analysis(changed, spec, True)
    with pytest.raises(ValueError, match="all declared"):
        analysis({key: row for key, row in rows.items() if not key.endswith("-seed42")}, spec, True)
    rows["D_swiglu_gate-seed42"]["bpb"] = float("nan")
    with pytest.raises(ValueError, match="BPB"):
        analysis(rows, spec, True)


def test_matched_trial_verifies_checkpoint_data_schedule_and_model():
    spec = json.loads(RECIPE.read_bytes())
    flags = dict(plan(spec, True))["E_swiglu_add_gate-seed137"]
    args = base_parser().parse_args(flags)
    model = preview_model(args, 32768, args.compute_dtype)
    counts = model.num_scaling_params()
    tokens = args.num_iterations * args.total_batch_size
    row = dict(params=counts["total"], scaling_params=counts["transformer_matrices"] + counts["lm_head"],
               active_matmul_params=model.num_matmul_params(), estimated_flops=tokens * model.estimate_flops(),
               tokens=tokens, bpb=1.25)
    states = [dict(config=dict(rank=rank, world_size=2, split="train", dataset_signature="a" * 64,
                               shuffle_seed=137)) for rank in range(2)]
    meta = dict(
        **bind_model_config(model.config),
        model_init_seed=137, training_schedule=vars(args).copy(), dataloader=dict(states=states),
        tokenizer=dict(sha256="d" * 64),
        user_config=dict(eval_tokens=args.eval_tokens, dataset_path=args.dataset_path),
        loop_state=dict(cumulative_data_metrics=dict(supervised_tokens=tokens - 42)),
        validation_details=dict(bpb=1.25, scored_bytes=200, unique_documents=2, max_batches=1),
        validation_data_fingerprint="b" * 64, validation_protocol="finite-one-pass-v2",
        training_policy=dict(attention_backend="sdpa", reset_document_positions=True),
    )
    pending = row.copy()
    controls = _verify_matched_trial(row, meta, args, 2)
    assert row["supervised_tokens"] == tokens - 42
    assert row["train_dataset_signature"] == "a" * 64
    for key in ("model_seed", "data_shuffle_seed", "num_iterations", "total_batch_size"):
        changed = copy.deepcopy(meta)
        changed["training_schedule"][key] += 1
        with pytest.raises(ValueError, match=key):
            _verify_matched_trial(row, changed, args, 2)
    with pytest.raises(ValueError, match="active_matmul_params"):
        _verify_matched_trial(dict(row, active_matmul_params=1), meta, args, 2)
    other = base_parser().parse_args(dict(plan(spec, True))["F_swiglu_wider-seed137"])
    with pytest.raises(ValueError, match="architecture"):
        _verify_matched_trial(row, meta, other, 2)
    changed = copy.deepcopy(meta)
    changed["validation_details"]["scored_bytes"] += 1
    assert _verify_matched_trial(pending.copy(), changed, args, 2) != controls
    with pytest.raises(ValueError, match="validation_scored_bytes"):
        _verify_matched_trial(row.copy(), changed, args, 2)
    states[1]["config"]["dataset_signature"] = "c" * 64
    with pytest.raises(ValueError, match="rank 1"):
        _verify_matched_trial(row, meta, args, 2)
    states[0]["config"]["dataset_signature"] = "c" * 64
    assert _verify_matched_trial(pending.copy(), meta, args, 2) != controls
    with pytest.raises(ValueError, match="train_dataset_signature"):
        _verify_matched_trial(row.copy(), meta, args, 2)
