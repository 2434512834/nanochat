import json
import sys

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts.stage_train import encode_row
from scripts.stage_pipeline import read_manifest
from test_checkpoint_manager import make_tokenizer, small_config


def test_kd_adapter():
    tok = make_tokenizer()
    legacy = dict(prompt="Q", response="A", teacher="teacher-id")
    chat = {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}
    assert list(encode_row(legacy, "distill", tok, 32)) == list(encode_row(chat, "distill", tok, 32))
    for bad in (dict(legacy, teacher=""), dict(legacy, response=" "), {**legacy, **chat}):
        with pytest.raises(ValueError):
            list(encode_row(bad, "distill", tok, 32))


def test_formal_pipeline_requires_gates(tmp_path):
    path = tmp_path / "plan.json"
    plan = dict(version=1, profile="formal", source=dict(dir="base", step=1),
                stages=[dict(name="cpt", mode="cpt", steps=2, output_dir="cpt")])
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="gate"):
        read_manifest(path)


@pytest.mark.parametrize("mode", ["dpo", "distill"])
def test_prompt_guard(tmp_path, monkeypatch, mode):
    from scripts.stage_train import main
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len = 64
    cfg.compute_dtype = "float32"
    model = GPT(cfg)
    model.init_weights()
    save_checkpoint(tmp_path / "src", 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    args = [mode, "--source-dir", str(tmp_path / "src"), "--source-step", "0",
            "--steps", "1", "--device", "cpu", "--data-guard", "reject", "--example-storage", "disk",
            "--output-dir", str(tmp_path / "out")]
    for name, question, answer in [("train", "same   Q", "A"), ("validation", "same Q", "B")]:
        row = (dict(prompt=question, chosen=answer, rejected="C") if mode == "dpo"
               else dict(prompt=question, response=answer, teacher="teacher-id"))
        path = tmp_path / name
        path.write_text(json.dumps(row))
        args.extend(["--" + name, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="Validation leakage"):
        main(mode)
    assert not (tmp_path / "out" / "meta_000001.json").exists()
    if mode == "distill":
        (tmp_path / "validation").write_text(json.dumps(dict(prompt="new", response="B", teacher="teacher-id")))
        main(mode)
        _, _, meta = build_model(tmp_path / "out", 1, torch.device("cpu"), "eval")
        assert meta["stage_training"]["inputs"]["train"]["teacher_counts"] == {"teacher-id": 1}


def test_group_and_parent_leak():
    from nanochat.training_routes.admission import SplitGuard
    guard = SplitGuard("cpt")
    guard.check({"group_id": "A", "sample_id": "42"}, True)
    for row in ({"group_id": "A"}, {"parent_id": 42}):
        with pytest.raises(ValueError, match="leakage"):
            guard.check(row, False)


def test_local_holdout_bound():
    from nanochat.training_routes.holdout import local_proof
    from scripts.chat_rl_state import verify_sft_validation_partition

    def row(q):
        return {"messages": [{"role": "user", "content": q},
                             {"role": "assistant", "content": "Answer"}]}

    dev = [row("Question 1")]
    data = {"train": [row("different")], "val": [row("validation")]}
    proof = local_proof(data, dev, 10, "gsm", "sft")
    state = dict(format_version=3, data_fingerprint="sft", config={"validation_partition": proof})
    expected = {k: v for k, v in proof.items() if k != "local_overlap_check"}
    assert verify_sft_validation_partition({"sft_resume": state}, expected) == proof
    state["data_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="holdout"):
        verify_sft_validation_partition({"sft_resume": state}, expected)
    data["train"].append(row("Question  １"))
    with pytest.raises(ValueError, match="overlap"):
        local_proof(data, dev, 10, "gsm", "sft")


@pytest.mark.parametrize("extra", [True, False])
def test_changed_reference_rejected(tmp_path, extra):
    from scripts.stage_pipeline import verify_teachers
    tok = make_tokenizer()
    cfg = small_config(tok)
    model = GPT(cfg)
    model.init_weights()
    save_checkpoint(tmp_path, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    meta = json.loads((tmp_path / "meta_000000.json").read_text())
    ref = dict(checkpoint_dir=str(tmp_path), step=0, checkpoint_id=meta["checkpoint_id"])
    record = {"settings": {"extra_teachers": [ref]}} if extra else {"settings": {}, "reference": ref}
    verify_teachers(record)
    ref["checkpoint_id"] = "old"
    with pytest.raises(ValueError, match="checkpoint changed"):
        verify_teachers(record)


def test_formal_guard(tmp_path):
    path = tmp_path / "formal.json"
    stage = dict(name="cpt", mode="cpt", steps=1, output_dir="out",
                 gates=[dict(split="validation", metric="loss", op="max", value=4)])
    plan = dict(version=1, profile="formal", source=dict(dir="src", step=0), stages=[stage])
    path.write_text(json.dumps(plan))
    assert "--data-guard=reject" in read_manifest(path)[1][0]["args"]
    stage["gates"].append(dict(split="replay_validation", metric="loss", op="max_increase", value=0.1))
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="replay gate"):
        read_manifest(path)
    stage["gates"].pop()
    stage["args"] = ["--data-guard", "off"]
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="disable"):
        read_manifest(path)


def test_formal_cpt_profile_guard_and_replay_gate(tmp_path):
    profile = tmp_path / "data.json"
    profile.write_text(json.dumps({"version": 1, "presets": {
        "tiny": {"context_tokens": 32, "cpt": [
            "--train", "train.jsonl", "--validation", "val.jsonl",
            "--replay-validation", "replay.jsonl", "--data-guard=dedup",
        ]}}}), encoding="utf-8")
    plan = tmp_path / "plan.json"
    stage = dict(name="cpt", mode="cpt", steps=1, output_dir=str(tmp_path / "out"),
                 args=["--data-profile", str(profile), "tiny"], gates=[
                     dict(split="validation", metric="loss", op="max", value=4),
                     dict(split="replay_validation", metric="loss", op="max_increase", value=0.1),
                 ])
    plan.write_text(json.dumps(dict(version=1, profile="formal",
                                    source=dict(dir=str(tmp_path / "src"), step=0),
                                    stages=[stage])), encoding="utf-8")
    assert read_manifest(plan)[1][0]["args"] == stage["args"]
    stage["args"] += ["--data-guard=off"]
    plan.write_text(json.dumps(dict(version=1, profile="formal",
                                    source=dict(dir=str(tmp_path / "src"), step=0),
                                    stages=[stage])), encoding="utf-8")
    with pytest.raises(ValueError, match="disable formal data checks"):
        read_manifest(plan)


def test_dense_campaign_requires_explicit_step_counts():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-m", "scripts.dense_campaign", "--dataset", "data",
                             "--run-dir", "unused"], text=True, capture_output=True)
    assert result.returncode == 2
    assert "--base-steps" in result.stderr and "--sft-steps" in result.stderr


def test_disk_guard_and_sampling_parity():
    from contextlib import ExitStack
    import random
    from types import SimpleNamespace
    from nanochat.training_routes.disk_examples import DiskExamples
    from nanochat.training_routes.sampling import draw, prepare_datasets

    with ExitStack() as resources:
        disk = DiskExamples(resources)
        rows = [(([1, 2], [2, 3]),), (([3], [4]),), (([3], [4]),)]
        disk.extend(rows)
        opts = SimpleNamespace(data_guard="dedup", sampler="length", initial_fraction=.25,
                               steps=3, hard_candidates=2)
        for source in (disk, rows):
            prepare_datasets({"train": source}, [], opts)
        assert list(disk) == rows and len(rows) == 2
        for method in ("length", "uniform", "hard"):
            opts.sampler = method
            def sample(data):
                rng = random.Random(3)
                return [draw(data, rng, opts, i, lambda e: (torch.tensor(len(e[0][0])), None))
                        for i in range(1, 4)]
            assert sample(disk) == sample(rows)
    assert disk.file.closed


def test_legacy_kd_provenance(tmp_path):
    from scripts.chat_rl_state import verify_stage_partition
    partition = {"version": 1, "shuffle_seed": 42, "holdout_fraction": .05, "gsm8k": {"size": 3}}
    state = dict(format_version=3, data_fingerprint="sft", config={"validation_partition": partition})
    path = tmp_path / "kd.jsonl"
    path.write_text(json.dumps(dict(prompt="seen", response="A", teacher="T")))
    from eval.fixed_scoring import sha256_file
    info = dict(path=str(path), sha256=sha256_file(path), objective="response_ce")
    meta = {"stage_training": dict(objective="response_ce",
            rl_provenance=dict(sft_resume=state, datasets=[info]))}
    def dev(q):
        return [{"messages": [{"role": "user", "content": q}]}]
    assert verify_stage_partition(meta, "distill", partition, dev("different")) == partition
    with pytest.raises(ValueError, match="overlap"):
        verify_stage_partition(meta, "distill", partition, dev("seen"))


def test_real_local_sft_rl_holdout(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from nanochat.run_identity import fingerprint_manifested_parquet
    from scripts.chat_rl_state import verify_sft_validation_partition
    from test_sft_trajectory import _run
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    cfg.sequence_len = 64
    model = GPT(cfg)
    model.init_weights()
    root = tmp_path / "run"
    save_checkpoint(root / "base_checkpoints" / "trajectory", 0, model.state_dict(), None,
                    {**bind_model_config(cfg), "base_lr_scale": (64 / 524288) ** 0.5, "training_schedule": {"total_batch_size": 64}},
                    tokenizer=tok)
    gsm = root / "task_data" / "openai--gsm8k" / "main" / "train"
    gsm.mkdir(parents=True)
    pq.write_table(pa.table({"question": ["first?", "second?"], "answer": ["#### 1", "#### 2"]}),
                   gsm / "tiny.parquet")
    manifest = gsm / "manifest.json"
    manifest.write_text(json.dumps(dict(cache_version=1, repo_id="openai/gsm8k",
                                        subset="main", split="train", files=["tiny.parquet"])))
    for split in ("train", "val"):
        target = tmp_path / "data" / split
        target.mkdir(parents=True)
        rows = [dict(text=f"{split} {i}", turns=[f"{split} q{i}", "one two three"]) for i in range(8)]
        pq.write_table(pa.Table.from_pylist(rows), target / "tiny.parquet")
    args = ["--device-type=cpu", "--attention-backend=sdpa", "--model-tag=trajectory",
            "--model-step=0", "--sft-dataset-path", str(tmp_path / "data"), "--verify-rl-holdout",
            "--max-seq-len=64", "--device-batch-size=1", "--total-batch-size=64",
            "--num-iterations=1", "--eval-every=-1", "--eval-tokens=64",
            "--chatcore-every=-1", "--save-every=1", "--load-optimizer=0",
            "--min-val-examples=1", "--min-val-targets=1", "--min-val-task-examples=1"]
    result = _run(args, root)
    assert result.returncode == 0, result.stdout + result.stderr
    meta = json.loads((root / "chatsft_checkpoints" / "trajectory" / "meta_000001.json").read_text())
    expected = dict(version=1, shuffle_seed=42, holdout_fraction=.05,
                    gsm8k=dict(source_split="train", source_size=2, train_stop=1, dev_start=1,
                               dev_size=1, source_fingerprint=fingerprint_manifested_parquet(manifest)))
    proof = verify_sft_validation_partition(meta, expected)
    assert proof["local_overlap_check"]["rows"] == {"train": 8, "val": 8}


def test_cross_stage_overlap_before_training(tmp_path):
    from nanochat.training_routes.pipeline_audit import audit_stage_splits
    stages = []
    for i, mode in enumerate(("cpt", "dpo")):
        stage = dict(mode=mode, name=str(i), args=[])
        for split in ("train", "validation"):
            path = tmp_path / f"{mode}_{split}"
            text = "shared" if (i == 0) == (split == "train") else mode
            row = {"text": text} if i == 0 else dict(prompt=text, chosen="a", rejected="b")
            path.write_text(json.dumps(row))
            stage["args"].extend(["--" + split, str(path)])
        stages.append(stage)
    with pytest.raises(ValueError, match="Validation leakage"):
        audit_stage_splits(stages)
