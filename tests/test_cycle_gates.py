import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
import pytest

from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint, load_optimizer_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.stage_optimizer import STAGE_OPTIMIZER_LAYOUT
from scripts import training_cycle as cycle
from scripts.stage_pipeline import GateRejected
from test_checkpoint_manager import make_tokenizer, small_config


def test_verified_teacher(tmp_path, monkeypatch):
    from scripts import kd_generate
    prompts = tmp_path / "input.jsonl"
    targets = tmp_path / "output.jsonl"
    prompts.write_text(json.dumps(dict(prompt="1+2", answer="3", verifier="numeric_last")))
    candidates = iter(["4", "1+2=3"])
    monkeypatch.setattr(kd_generate, "generate", lambda *a, **kw: next(candidates))
    monkeypatch.setattr(kd_generate, "build_model", lambda *a: (None, None, {"checkpoint_id": "teacher"}))
    monkeypatch.setattr(sys, "argv", ["kd", "--source", "local", "--source-step=1", "--reject-samples=2",
                                      "--prompts", str(prompts), "--output", str(targets)])
    kd_generate.main()
    assert json.loads(targets.read_bytes())["response"] == "1+2=3"


@pytest.mark.parametrize("prompt,split", [("held prompt", None), ("other prompt", "test")])
def test_teacher_prompts_are_audited_before_generation(tmp_path, monkeypatch, prompt, split):
    prompts = tmp_path / "prompts.jsonl"
    validation = tmp_path / "validation.jsonl"
    row = {"prompt": prompt}
    if split is not None:
        row["split"] = split
    prompts.write_text(json.dumps(row), encoding="utf-8")
    validation.write_text('{"prompt":"independent validation","response":"answer","teacher":"local"}\n', encoding="utf-8")
    stage = dict(mode="distill", args=["--validation", str(validation)],
                 generate=["--prompts", str(prompts), "--source=teacher", "--source-step=1"])
    cases = [{"messages": [{"role": "user", "content": "held prompt"}]}]
    monkeypatch.setattr(cycle, "execute", lambda *args: pytest.fail("teacher launch preceded split audit"))
    with pytest.raises(ValueError, match="Validation leakage|Forbidden declared split"):
        cycle.prepare_teacher_targets(tmp_path, [stage], [dict(stage, name="0")], cases, {})


def test_teacher_rejects_mutated_prompt_bytes_before_loading_model(tmp_path, monkeypatch):
    from eval.fixed_scoring import sha256_file
    from scripts import kd_generate

    prompts = tmp_path / "clean.jsonl"
    validation = tmp_path / "validation.jsonl"
    prompts.write_text('{"prompt":"approved training prompt"}\n', encoding="utf-8")
    validation.write_text('{"prompt":"independent validation","response":"answer","teacher":"local"}\n', encoding="utf-8")
    stage = dict(mode="distill", args=["--validation", str(validation)],
                 generate=["--prompts", str(prompts), "--source=teacher", "--source-step=1"])
    expected = sha256_file(prompts)

    def dispatch(module, args):
        assert module == "kd_generate"
        assert args[args.index("--expected-prompts-sha256") + 1] == expected
        prompts.write_text('{"prompt":"changed after admission"}\n', encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [module, *args])
        kd_generate.main()

    monkeypatch.setattr(cycle, "execute", dispatch)
    monkeypatch.setattr(cycle, "_verify_candidate_checkpoint", lambda *args, **kwargs: {"checkpoint_id": "teacher"})
    monkeypatch.setattr(kd_generate, "build_model", lambda *args: pytest.fail("mutated prompts reached teacher"))
    with pytest.raises(ValueError, match="changed after the split audit"):
        cycle.prepare_teacher_targets(tmp_path, [stage], [dict(stage, name="0")], [], {})
    assert not (tmp_path / "teacher-0.jsonl").exists()


@pytest.mark.parametrize("change", ["prompts", "targets", "checkpoint", "receipt"])
def test_teacher_generated_targets_require_matching_receipt(tmp_path, monkeypatch, change):
    prompts = tmp_path / "clean.jsonl"
    validation = tmp_path / "validation.jsonl"
    prompts.write_text('{"prompt":"training prompt"}\n', encoding="utf-8")
    validation.write_text('{"prompt":"independent validation","response":"answer","teacher":"local"}\n', encoding="utf-8")
    checkpoint = {"checkpoint_id": "teacher"}
    monkeypatch.setattr(cycle, "_verify_candidate_checkpoint", lambda *args, **kwargs: checkpoint)
    calls = []

    def dispatch(module, args):
        calls.append(module)
        assert args[args.index("--expected-teacher-checkpoint-id") + 1] == "teacher"
        output = Path(args[args.index("--output") + 1])
        output.write_text('{"prompt":"training prompt","response":"answer","teacher":"teacher"}\n', encoding="utf-8")

    monkeypatch.setattr(cycle, "execute", dispatch)

    def prepare():
        stage = dict(mode="distill", args=["--validation", str(validation)],
                     generate=["--prompts", str(prompts), "--source=teacher", "--source-step=1"])
        return cycle.prepare_teacher_targets(tmp_path, [stage], [dict(stage, name="0")], [], {})

    first = prepare()
    assert prepare() == first
    assert calls == ["kd_generate"]
    if change == "prompts":
        prompts.write_text('{"prompt":"different training prompt"}\n', encoding="utf-8")
    elif change == "targets":
        (tmp_path / "teacher-0.jsonl").write_text(
            '{"prompt":"training prompt","response":"different answer","teacher":"teacher"}\n', encoding="utf-8",
        )
    elif change == "checkpoint":
        checkpoint["checkpoint_id"] = "replaced"
    else:
        (tmp_path / "teacher-0.source.json").unlink()
    with pytest.raises(ValueError, match="Cached teacher targets differ"):
        prepare()
    assert calls == ["kd_generate"]


@pytest.mark.parametrize("status", ["signal_stopped", "budget_stopped", "evaluation_pending", "evaluation_failed"])
def test_base_terminal_evaluation_resumes_at_final_step(tmp_path, monkeypatch, status):
    (tmp_path / "meta_000004.json").touch()
    run = {"status": status}
    calls = []
    monkeypatch.setattr(cycle, "find_last_step", lambda *a, **kw: 4)
    monkeypatch.setattr(cycle, "direct_final_checkpoint", lambda *a, **kw:
                        SimpleNamespace(step=4) if run["status"] == "complete" else None)

    def execute(module, args):
        calls.append((module, args[-2:]))
        run["status"] = "complete"

    monkeypatch.setattr(cycle, "execute", execute)
    stage = dict(mode="base", steps=4)
    assert cycle.train_direct(stage, tmp_path, None) == 4
    assert cycle.train_direct(stage, tmp_path, None) == 4
    assert calls == [("base_train", ["--resume-from-step", "4"])]


def test_base_bpb_gate_preserves_chat_monitoring_and_sft_floor(tmp_path, monkeypatch):
    import nanochat.tokenizer

    monkeypatch.setattr(nanochat.tokenizer, "get_tokenizer", make_tokenizer)
    monkeypatch.setattr(cycle, "load_suite", lambda *a, **k: ([], "digest"))
    monkeypatch.setattr(cycle, "audit_stage_splits", lambda *a: None)
    monkeypatch.setattr(cycle, "execute", lambda *a: None)
    monkeypatch.setattr(cycle, "train_direct", lambda *a: None)
    checkpoint = dict(val_bpb=1.25, validation_details=dict(bpb=1.25, scored_bytes=256),
                      optimization_run=dict(final_evaluation_complete=True,
                                            eligible_for_full_schedule_ranking=True))
    monkeypatch.setattr(cycle, "_verify_candidate_checkpoint",
                        lambda path, *a, **kw: dict(checkpoint, checkpoint_id=str(path)))
    spec = dict(stages=[dict(mode="tokenizer"), dict(mode="base", steps=1), dict(mode="sft", steps=1)],
                evaluations=[dict(suite="facts", sha256="digest", min_accuracy=.6, max_drop=.02)],
                stage_promotion={"base": dict(metric="val_bpb", op="max", value=1.25)})

    def evaluate(*args):
        path = args[-1] / "report.json"
        cycle.publish(path, {"scoring": {"normalized": {"overall": {"accuracy": next(scores)}}}})
        return path

    def run(root):
        return cycle.run_cycle(dict(spec, run_dir=str(root)), None, evaluate, GateRejected)

    scores = iter([0., .59])
    with pytest.raises(GateRejected, match="sft failed evaluation"):
        run(tmp_path / "rejected")
    parent = json.loads((tmp_path / "rejected/promoted.json").read_bytes())
    assert parent["mode"] == "base" and parent["scores"] == [0.]
    assert parent["chat_thresholds_passed"] is False
    assert parent["stage_promotion"]["observed"] == 1.25
    scores = iter([.99, .61])
    best = run(tmp_path / "accepted")
    assert best["mode"] == "sft" and best["best_scores"] == [.61]
    scores = iter([1.])
    spec["stage_promotion"]["base"]["value"] = 1.2
    with pytest.raises(GateRejected, match="val_bpb"):
        run(tmp_path / "high-bpb")
    assert not (tmp_path / "high-bpb/promoted.json").exists()
    checkpoint["optimization_run"]["final_evaluation_complete"] = False
    scores = iter([1.])
    with pytest.raises(ValueError, match="complete final BPB"):
        run(tmp_path / "stale")


def test_stage_metrics_require_valid_measurements_and_direction():
    from eval.promotion import assess_stage, validate_stage_promotion

    mid = dict(metric="validation_loss_change", op="max", value=0.)
    indexer = dict(metric="attention_mass", op="min", value=.8)
    validate_stage_promotion({"cpt": mid, "context": mid, "indexer": indexer}, cycle.ORDER)
    checkpoint = dict(stage_training=dict(before={"validation": {"loss": 2.}},
                                          after={"validation": {"loss": 1.5}}))
    assert assess_stage("cpt", mid, checkpoint)["observed"] == -.5
    checkpoint["stage_training"]["after"]["validation"]["loss"] = 2.1
    assert not assess_stage("context", mid, checkpoint)["passed"]
    assert assess_stage("indexer", indexer, {"indexer_quality": {"attention_mass": .8}})["passed"]
    for bad in (True, float("nan"), float("inf"), None, -1.):
        with pytest.raises(ValueError):
            assess_stage("indexer", indexer, {"indexer_quality": {"attention_mass": bad}})
        with pytest.raises(ValueError):
            validate_stage_promotion({"base": dict(metric="val_bpb", op="max", value=bad)}, cycle.ORDER)
    for mode in ("sft", "dpo", "indexer", "unknown"):
        with pytest.raises(ValueError):
            validate_stage_promotion({mode: mid}, cycle.ORDER)


def test_formal_base_requires_improvement_on_same_validation():
    from eval.promotion import assess_stage, validate_stage_promotion

    rules = json.loads(Path("configs/training/formal_cycle.json").read_bytes())["stage_promotion"]
    validate_stage_promotion(rules, cycle.ORDER)
    rule = rules["base"]
    initial = dict(fingerprint="a" * 64, bpb=1.5, scored_bytes=256)
    details = dict(bpb=1.5, scored_bytes=256, initial_validation=initial)
    checkpoint = dict(val_bpb=1.5, validation_details=details, validation_data_fingerprint="a" * 64,
                      optimization_run=dict(final_evaluation_complete=True, eligible_for_full_schedule_ranking=True))
    assert not assess_stage("base", rule, checkpoint)["passed"]
    initial["bpb"] = 1.6
    assert assess_stage("base", rule, checkpoint)["passed"]
    for bad in (None, {}, dict(initial, scored_bytes=0), dict(initial, fingerprint="b" * 64),
                dict(initial, bpb=float("nan")), dict(initial, bpb=True)):
        details["initial_validation"] = bad
        with pytest.raises(ValueError):
            assess_stage("base", rule, checkpoint)
    with pytest.raises(ValueError):
        validate_stage_promotion({"base": dict(rule, value=0.01)}, cycle.ORDER)


def test_example_plan(tmp_path):
    from scripts.stage_pipeline import read_manifest
    from scripts.stage_train import sampling_schedule
    from scripts.training_cli import base_parser
    spec = json.loads(Path("configs/training/training_cycle.example.json").read_bytes())
    stages = cycle.validate(spec)
    for gate in spec["evaluations"]:
        cycle.load_suite(gate["suite"], expected_sha256=gate["sha256"])
    assert base_parser().parse_args(stages[1]["args"]).mtp_depth == 0
    sampling_schedule(Path("configs/training/joint_schedule.example.json"), {"train", "agent"}, 100)
    for stage in stages:
        if stage["mode"] in cycle.NATIVE:
            item = dict(stage, name="candidate", mode=cycle.NATIVE[stage["mode"]], output_dir=str(tmp_path/"out"))
            path = tmp_path / "native.json"
            cycle.publish(path, dict(version=1, profile="formal", source=dict(dir=str(tmp_path), step=1), stages=[item]))
            read_manifest(path)


def test_skipped_and_best(tmp_path, monkeypatch):
    import nanochat.tokenizer
    monkeypatch.setattr(nanochat.tokenizer, "get_tokenizer", make_tokenizer)
    monkeypatch.setattr(cycle, "load_suite", lambda *a, **k: ([], "digest"))
    audited = {"train": ("train.jsonl", "a" * 64), "validation": ("val.jsonl", "b" * 64)}
    monkeypatch.setattr(cycle, "audit_stage_splits", lambda stages, *a: {
        item["name"]: audited for item in stages
    })
    monkeypatch.setattr(cycle, "execute", lambda *a: None)
    monkeypatch.setattr(cycle, "train_direct", lambda *a: None)
    monkeypatch.setattr(cycle, "_verify_candidate_checkpoint",
                        lambda path, *a, **kw: {"checkpoint_id": str(path)})
    stages = [{"mode": "tokenizer"}] + [dict(mode=m, steps=1, optional=m == "distill")
        for m in ("base", "cpt", "context", "sft", "distill", "rlvr", "joint", "dpo")]
    stages[3]["args"] = ["--extend-context-to=4096"]
    stages[7]["args"] = ["--task", "math", "math.jsonl", "--joint-policy"]
    root = tmp_path / "r"
    gates = [dict(suite="s", sha256="digest", min_accuracy=.1, max_drop=.1)]
    scores = iter([.2, .3, .4, .6, .2, .7, .9, .85])
    def evaluate(*args):
        path = args[-1] / "report.json"
        cycle.publish(path, {"scoring": {"normalized": {"overall": {"accuracy": next(scores)}}}})
        return path
    def native(path):
        spec = json.loads(path.read_bytes())
        assert spec["stages"][0]["expected_data_sha256"] == {label: data[1] for label, data in audited.items()}
        if path.name == "stage-6.json":
            assert "chatsft_checkpoints" in spec["source"]["dir"]
    best = cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(root)), native, evaluate, GateRejected)
    assert best["mode"] == "joint"
    assert json.loads((root / "promoted.json").read_bytes())["mode"] == "dpo"
    assert not json.loads((root / "decision-5.json").read_bytes())["passed"]
    spec = dict(stages=stages, evaluations=gates, run_dir=str(root))
    (root / "context-1.json").write_text('{"uncommitted": true}')
    assert cycle.run_cycle(spec, native, evaluate, GateRejected) == best
    journal = json.loads((root / "run_manifest.json").read_bytes())
    assert journal["status"] == "completed"
    assert journal["stages"]["5"]["status"] == "skipped"
    assert journal["stages"]["8"]["evaluation"] == {"status": "completed", "passed": True}
    assert [attempt["mode"] for attempt in journal["attempts"]] == ["fresh", "resume"]
    (root / "eval-1-0.json").write_text("{}")
    with pytest.raises(ValueError, match="Committed cycle artifact changed"):
        cycle.run_cycle(spec, native, evaluate, GateRejected)
    scores = iter([0.0])
    rejected = tmp_path / "rejected"
    with pytest.raises(GateRejected, match=r"base failed evaluation.*0.00%.*decision-1.json"):
        cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(rejected)),
                        native, evaluate, GateRejected)
    assert not (rejected / "promoted.json").exists()
    from scripts import self_improve
    scores = iter([.2, .3, .4, .6, .2, .7, .9, .85, .1, .95])
    def repair(config, promotion_check, **kwargs):
        assert config["source"]["dir"] == json.loads((root/"promoted.json").read_bytes())["dir"]
        candidate = dict(dir="candidate", checkpoint_id="candidate", step=1)
        assert not promotion_check(candidate, 0)
        assert promotion_check(candidate, 1)
        return candidate
    monkeypatch.setattr(self_improve, "run", repair)
    root = tmp_path / "repair"
    best = cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(root), self_improve={}),
                           native, evaluate, GateRejected)
    assert best["mode"] == "self_improve"
    assert cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(root), self_improve={}),
                           native, evaluate, GateRejected) == best


def test_cycle_recovers_committed_stage_before_promotion_pointer(tmp_path, monkeypatch):
    import nanochat.tokenizer
    monkeypatch.setattr(nanochat.tokenizer, "get_tokenizer", make_tokenizer)
    monkeypatch.setattr(cycle, "load_suite", lambda *a, **k: ([], "digest"))
    monkeypatch.setattr(cycle, "audit_stage_splits", lambda *a, **k: {})
    monkeypatch.setattr(cycle, "execute", lambda *a: None)
    monkeypatch.setattr(cycle, "_verify_candidate_checkpoint",
                        lambda path, *a, **kw: {"checkpoint_id": str(path)})
    calls = []
    monkeypatch.setattr(cycle, "train_direct", lambda stage, *a: calls.append(stage["mode"]))
    root = tmp_path / "cycle"
    spec = dict(run_dir=str(root), stages=[dict(mode="tokenizer"), dict(mode="base", steps=1)],
                evaluations=[dict(suite="dev", sha256="digest", min_accuracy=.1, max_drop=.1)])
    publish = cycle.publish

    def evaluate(*args):
        calls.append("eval")
        report = args[-1] / "report.json"
        publish(report, {"scoring": {"normalized": {"overall": {"accuracy": .5}}}})
        return report

    def interrupt_on_pointer(path, value):
        if path.name == "best.json":
            raise KeyboardInterrupt
        publish(path, value)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(cycle, "publish", interrupt_on_pointer)
        with pytest.raises(KeyboardInterrupt):
            cycle.run_cycle(spec, None, evaluate, GateRejected)
    state = json.loads((root / "run_manifest.json").read_bytes())
    assert state["status"] == "interrupted" and state["stages"]["1"]["status"] == "completed"
    assert not (root / "promoted.json").exists()
    # Model abrupt process death after the commit, before any shutdown handler wrote the attempt status.
    state["attempts"][-1]["status"] = state["status"] = "running"
    publish(root / "run_manifest.json", state)
    best = cycle.run_cycle(spec, None, evaluate, GateRejected)
    assert calls == ["base", "eval"]
    assert json.loads((root / "promoted.json").read_bytes()) == best
    restored = json.loads((root / "run_manifest.json").read_bytes())
    assert restored["run_id"] == state["run_id"]
    assert [attempt["status"] for attempt in restored["attempts"]] == ["interrupted", "completed"]


def test_cycle_publish_syncs_data_before_rename_and_directory_after(tmp_path, monkeypatch):
    import nanochat.run_identity
    events = []
    path = tmp_path / "state.json"
    real_replace = nanochat.run_identity.os.replace

    def replace(source, destination):
        events.append("replace")
        return real_replace(source, destination)

    monkeypatch.setattr(nanochat.run_identity.os, "fsync", lambda fd: events.append("file"))
    monkeypatch.setattr(nanochat.run_identity.os, "replace", replace)
    monkeypatch.setattr(cycle, "_sync_directory", lambda directory: events.append("directory"))
    cycle.publish(path, {"status": "completed"})
    assert events == ["file", "replace", "directory"]
    assert json.loads(path.read_bytes()) == {"status": "completed"}


@pytest.mark.parametrize("joint", [False, True, "sharded", "bad_loss", "bad_reward", "bad_reward_nan", "bad_joint"])
def test_parallel_rlvr(tmp_path, joint):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    config.sequence_len = 128
    if joint == "sharded":
        config.experts, config.expert_top_k = 4, 2
    model = GPT(config)
    model.init_weights()
    src, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    for split in ("train", "validation"):
        (tmp_path / split).write_text(json.dumps(dict(prompt=split, answer="2", verifier="numeric_last")))
    worker = tmp_path / "worker.py"
    worker.write_text("""
import os
from pathlib import Path
import torch
from nanochat.gpt import GPT
from test_checkpoint_manager import make_tokenizer
from scripts import stage_train
main = stage_train.main
tok = make_tokenizer()
def reply(self, prefix, *a, **kw):
    # One rank gets no signal. Both must take the same update.
    answer = "2" if os.environ["RANK"] == "0" and kw["seed"] % 2 else "3"
    return iter(tok.encode(answer) + [tok.encode_special("<|assistant_end|>")])
GPT.generate = reply
fault = os.environ["TEST_POLICY_FAULT"]
if fault.startswith("bad_"):
    from nanochat.training_routes import policy
    if os.environ["RANK"] == "0":
        if fault == "bad_loss":
            original = policy.clipped
            policy.clipped = lambda *args, **kwargs: original(*args, **kwargs) * float("nan")
        else:
            original = policy.sample_group
            def broken(*args, **kwargs):
                invalid = float("nan") if fault == "bad_reward_nan" else float("inf")
                return [(seq, invalid, *rest) for seq, reward, *rest in original(*args, **kwargs)]
            policy.sample_group = broken
    try:
        main("rlvr")
    except ValueError as exc:
        assert ("Nonfinite policy loss" if fault == "bad_loss" else "Nonfinite rewards") in str(exc)
    else:
        raise AssertionError("Rank accepted invalid policy update")
else:
    if fault in ("False", "True"):
        make_optimizer = stage_train.make_optimizer
        def observe(model, args):
            optimizer = make_optimizer(model, args)
            def save_rank_parameters(*_):
                destination = Path(__file__).with_name("parameters_rank" + os.environ["RANK"] + ".pt")
                torch.save({name: p.detach() for name, p in model.named_parameters()}, destination)
            optimizer.register_step_post_hook(save_rank_parameters)
            return optimizer
        stage_train.make_optimizer = observe
    main("rlvr")
""")
    flags = []
    if joint in (True, "sharded", "bad_joint"):
        flags.extend(["--joint-policy", "--kl-coef=.01", "--kl-target=.01"])
    elif joint:
        flags.append("--policy-epochs=2")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                    str(worker), "--parallel", "data", "--rollout-workers=2", "--device=cpu", "--steps=1",
                    "--train", str(tmp_path / "train"), "--validation", str(tmp_path / "validation"),
                    "--source-dir", str(src), "--source-step=0", "--output-dir", str(out),
                    *(["--expert-parallel","--policy-epochs=2"] if joint == "sharded" else []),
                    *flags,
                    "--verifier=mixed", "--group-size=8", "--accumulation-steps=3", "--prefetch-groups=2"],
                   env={**os.environ, "TEST_POLICY_FAULT": str(joint), "OMP_NUM_THREADS":"1", "PYTHONPATH":os.pathsep.join(
                       [str(Path.cwd()), str(Path.cwd() / "tests")])}, check=True, timeout=180)
    if isinstance(joint, str) and joint.startswith("bad_"):
        assert not list(out.glob("meta_*.json"))
        return
    states = [load_optimizer_checkpoint(out, 1, torch.device("cpu"), rank=r) for r in range(2)]
    if joint:
        assert states[0]["joint_control"] == states[1]["joint_control"]
        assert states[0]["joint_control"]["train"]["count"] == 48
    assert states[0]["state"]
    if joint == "sharded":
        from nanochat.checkpoint_manager import build_model
        merged, _, _ = build_model(out, 1, torch.device("cpu"), "eval")
        assert len(merged.transformer.h[0].mlp.experts) == 4
        assert len(states[0]["state"]) < len(list(merged.parameters()))
    else:
        weights = [torch.load(tmp_path / f"parameters_rank{rank}.pt", weights_only=True)
                   for rank in range(2)]
        torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)
        checkpoint, _, _ = load_checkpoint(out, 1, torch.device("cpu"), load_optimizer=False)
        torch.testing.assert_close(weights[0], {key: checkpoint[key] for key in weights[0]}, rtol=0, atol=0)
        assert any(not torch.equal(p, weights[0][name]) for name, p in model.named_parameters())

        shards = [state["stage_optimizer_shard"] for state in states]
        for rank, shard in enumerate(shards):
            assert (shard["layout"], shard["world_size"], shard["rank"]) == (STAGE_OPTIMIZER_LAYOUT, 2, rank)
        assert states[0]["param_groups"] == states[1]["param_groups"]
        assert shards[0]["param_groups"] == shards[1]["param_groups"]
        distinct_adamw = False
        for group, mapping in zip(states[0]["param_groups"], shards[0]["param_groups"], strict=True):
            if group["kind"] == "muon":
                chunks = [(len(group["params"]) + 1) // 2, *mapping["parameters"][0][1]]
                for state in states:
                    assert list(state["state"][group["params"][0]]["momentum_buffer"].shape) == chunks
                continue
            for index, (name, shape, _) in zip(group["params"], mapping["parameters"], strict=True):
                a, b = (state["state"][index] for state in states)
                if weights[0][name].numel() < 1024:
                    assert a["exp_avg"].shape == b["exp_avg"].shape == shape
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                else:
                    expected = (shape[0] // 2, *shape[1:])
                    assert a["exp_avg"].shape == b["exp_avg"].shape == expected
                    assert a["exp_avg_sq"].shape == b["exp_avg_sq"].shape == expected
                    assert a["step"] == b["step"] >= 1
                    distinct_adamw |= not torch.equal(a["exp_avg"], b["exp_avg"])
        assert distinct_adamw
