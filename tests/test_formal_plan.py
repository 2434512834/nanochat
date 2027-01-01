import json
from pathlib import Path

import pytest

from scripts.formal_plan import compile_recipe
from scripts.model_scale import estimate, build_model_meta
from scripts.scaling_law import plan, analysis
from scripts.training_cli import base_parser
from scripts.training_cycle import NATIVE, validate


def test_grid():
    spec = json.loads(Path("configs/training/formal_scaling.json").read_bytes())
    parser = base_parser()
    jobs = dict(plan(spec))
    assert len(jobs) == 12
    rows = {}
    for name, flags in jobs.items():
        args = parser.parse_args(flags)
        stats = estimate(args,spec["vocab_size"])
        target = int(args.target_flops)
        assert .99 < stats["estimated_flops"]/target <= 1
        rows[name] = dict(stats,target_flops=target,
                          bpb=.4+10/stats["active_matmul_params"]**.2+8/stats["tokens"]**.3)
    rows[next(iter(rows))]["estimated_flops"] = 1
    report = analysis(rows,spec,False)
    assert report["dense_bpb_forecast"]["params"] > 0
    assert report["frontier"][str(10**19)]["excluded"] == [next(iter(rows))]
    assert len(report["fit_trials"]) == 11
    original = report["dense_bpb_forecast"]
    rows[next(iter(rows))]["bpb"] = 100
    assert analysis(rows,spec,False)["dense_bpb_forecast"] == original


@pytest.mark.parametrize("attention,ep", [("csa2",2),("dsa",0),("dsa",2)])
def test_architecture(attention,ep):
    spec, stats = compile_recipe(16, attention, ep)
    assert stats["tokens"] == 20480 * 262144
    assert (any(s["mode"]=="indexer" for s in spec["stages"])) == (attention=="dsa")
    args = base_parser().parse_args(spec["stages"][1]["args"])
    assert args.ngram_buckets == 0
    assert args.residual_mode == "standard" and args.residual_span == 0
    if ep:
        assert stats["cpt_experts_per_rank"] == 32
        for entry in spec["stages"]:
            if entry["mode"] in ("base","sft"):
                assert entry["processes"] == ep and "--expert-parallel" in entry["args"]
        for stage in spec["stages"]:
            if stage["mode"] in {"cold_start", "joint", "agent"}:
                assert stage["processes"] == ep and "--expert-parallel" in stage["args"]
        assert "--expert-parallel" in spec["mid_training"]["runtime_args"]
    args.embedding_precision = "A"
    ref = build_model_meta(args,12,"mha",32768,"float32",aspect_ratio=64)
    assert not ref.config.csa_learned_pool and ref.config.dsa_score_gap is None


@pytest.mark.parametrize("options", [
    {"residual_mode": "attention-gated"},
    {"residual_mode": "streams", "residual_streams": 4},
    {"residual_span": 2, "gated_residual": True},
])
def test_formal_residual_options(options):
    spec, _ = compile_recipe(16, "dsa", 0, **options)
    args = base_parser().parse_args(spec["stages"][1]["args"])
    assert all(getattr(args, key) == value for key, value in options.items())


@pytest.mark.parametrize("ep", [0, 2])
def test_formal_compute_dtype_reaches_training_stages(ep, tmp_path):
    from scripts.mid_train import compile_plan

    spec, _ = compile_recipe(16, "dsa", ep, compute_dtype="bfloat16")
    for stage in spec["stages"]:
        mode = stage["mode"]
        if mode in NATIVE or mode in ("base", "sft"):
            assert "--compute-dtype=bfloat16" in stage["args"]
        elif mode == "indexer":
            assert stage["compute_dtype"] == "bfloat16"
        else:
            assert not any(arg.startswith("--compute-dtype") for arg in stage["args"])
    mid = compile_plan(spec["mid_training"], tmp_path)
    assert all("--compute-dtype=bfloat16" in stage["args"] for stage in mid["stages"])
    assert spec["self_improve"]["compute_dtype"] == "bfloat16"


def test_formal_tasks():
    from nanochat.reasoning.tasks import check_cold, read_tasks
    from nanochat.training_routes.pipeline_audit import audit_stage_splits
    from scripts.stage_train import sampling_schedule
    from test_checkpoint_manager import make_tokenizer
    spec = json.loads(Path("configs/training/formal_cycle.json").read_bytes())
    stages = validate(spec)
    cold = next(s for s in stages if s["mode"]=="cold_start")
    check_cold(cold, make_tokenizer())
    scheduled = [dict(s,mode=NATIVE[s["mode"]],name=str(i)) for i,s in enumerate(stages)
                 if s["mode"] in NATIVE]
    audit_stage_splits(scheduled, continual_paths=[spec["continual_config"]])
    names = {"train","science","logic","evidence"}
    for key in names | {"validation"}:
        name = "math" if key == "train" else key
        read_tasks(f"data/formal/{name}.jsonl","validation" if key=="validation" else "train")
    phases,_ = sampling_schedule(Path("configs/training/formal_joint_schedule.json"),names,500)
    assert all(set(keys)==names for keys,weights in phases.values())



def test_domain_gates(tmp_path):
    from scripts.stage_pipeline import read_manifest
    from eval.promotion import GateRejected, enforce_gates
    spec = json.loads(Path("configs/training/formal_cycle.json").read_bytes())
    joint = next(s for s in spec["stages"] if s["mode"]=="joint")
    joint.update(name="joint",output_dir=str(tmp_path/"out"))
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(dict(version=1,profile="formal",source=dict(dir="cold",step=1),stages=[joint])))
    _, stages = read_manifest(path)
    gates = stages[0]["gates"]
    scores = {g["metric"]:.9 for g in gates}
    scores["domain_accuracy_logic"] = .1
    with pytest.raises(GateRejected, match="logic"):
        enforce_gates("joint",dict(after=dict(validation=scores)),gates)
