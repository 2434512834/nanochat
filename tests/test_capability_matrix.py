import importlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_checkpoint_manager import make_tokenizer, small_config

from eval import capabilities as matrix
from eval.fixed_scoring import sha256_file
from eval.prepare import convert
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config


def test_same_modules():
    for old, new in (
        ("eval.base_eval", "eval.base_eval"),
        ("eval.fixed_eval", "eval.fixed_eval"),
        ("eval.context_probes", "eval.context_probes"),
        ("eval.fixed_scoring", "eval.fixed_scoring"),
    ):
        assert importlib.import_module(old) is importlib.import_module(new)


def test_no_compensation_and_no_drift():
    names = ["math", "coding", "chinese", "dialogue"]
    cfg = {k: dict(floor=0.2, max_regression=0.05, min_samples=100) for k in names}

    def rows(values):
        return {k: dict(score=s, total=100, protocol="p") for k, s in zip(names, values)}

    original = matrix.decide(cfg, rows([0.7] * 4))
    trial = matrix.decide(cfg, rows([0.78, 0.76, 0.58, 0.55]), original)
    assert trial["failures"] == names[2:] and not trial["passed"]
    middle = matrix.decide(cfg, rows([0.67] * 4), original)
    assert middle["passed"]
    assert not matrix.decide(cfg, rows([0.64] * 4), middle)["passed"]
    with pytest.raises(ValueError):
        matrix.decide(cfg, rows([0.99]))
    with pytest.raises(ValueError):
        matrix.decide(cfg, rows([float("nan")] * 4))


def test_prepare():
    row = dict(question="一加一", A="1", B="2", C="3", D="4", answer="B")
    assert convert("ceval", row, 1)["answer"] == "B"
    case = convert("gsm8k", dict(question="q", answer="result\n#### 1,002"), 1)
    assert case["answer"] == "1002" and case["metric"] == "gsm8k_final"
    assert "####" in case["messages"][0]["content"]
    with pytest.raises(ValueError, match="GSM8K reference"):
        convert("gsm8k", dict(question="q", answer="#### 1,02"), 1)
    assert convert("aime", dict(problem="q", answer=0), 2)["answer"] == "0"
    assert convert("bbh", dict(input="q", target="yes"), 1)["answer"] == "yes"
    assert convert("mmlu_pro", dict(question="q", options=["a", "b"], answer_index=0), 1)["answer"] == "A"


def test_external_binding(tmp_path):
    cfg = dict(
        type="external",
        protocol="official-v1",
        reports=str(tmp_path),
        sha256="a" * 64,
        floor=0.5,
        max_regression=0.02,
        min_samples=10,
    )
    matrix.validate({"bfcl": cfg})
    report = tmp_path / "bfcl" / "uid.json"
    report.parent.mkdir()
    data = dict(
        checkpoint_id="wrong",
        benchmark="bfcl",
        protocol="official-v1",
        dataset_sha256="a" * 64,
        total=12,
        score=0.6,
    )
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        matrix.external("bfcl", cfg, "uid")
    report.write_text(json.dumps(dict(data, checkpoint_id="uid")))
    assert matrix.external("bfcl", cfg, "uid")[:2] == (0.6, 12)


def test_real_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    tok = make_tokenizer()
    cfg = replace(small_config(tok), sequence_len=128, compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    directory = tmp_path / "source"
    save_checkpoint(directory, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    _, _, meta = build_model(directory, 0, torch.device("cpu"), "eval")
    text = tmp_path / "val.jsonl"
    text.write_text(json.dumps({"text": "short reference text."}) + "\n")
    fixed = tmp_path / "qa.jsonl"
    fixed.write_text(json.dumps(convert("bbh", dict(input="logic question", target="yes"), 1)) + "\n")
    suite = {
        name: dict(
            type="language",
            corpus=str(text),
            window=16,
            sha256=sha256_file(text),
            min_samples=1,
            max_regression=0.5,
            ceiling=99,
        )
        for name in matrix.LOWER
    }
    suite["bbh"] = dict(
        type="fixed",
        suite=str(fixed),
        sha256=sha256_file(fixed),
        domain="logic",
        min_samples=1,
        max_regression=0.1,
        floor=0,
        max_new_tokens=3,
    )
    matrix.validate(suite)
    report = matrix.evaluate(suite, directory, 0, meta["checkpoint_id"], tmp_path / "scores.json")
    assert report["passed"]
    assert report["results"]["bpb"]["score"] > 0
    assert report["results"]["validation_loss"]["score"] > 0
    assert report["results"]["bbh"]["total"] == 1
    assert (tmp_path / "scores-bbh.json").exists()


def test_cycle_rejects_regression(tmp_path, monkeypatch):
    import nanochat.tokenizer
    from eval.promotion import GateRejected
    from scripts import training_cycle as cycle

    monkeypatch.setattr(nanochat.tokenizer, "get_tokenizer", make_tokenizer)
    monkeypatch.setattr(cycle, "load_suite", lambda *a, **k: ([], "digest"))
    monkeypatch.setattr(cycle, "audit_stage_splits", lambda stages, *_: {stage["name"]: {} for stage in stages})
    monkeypatch.setattr(cycle, "execute", lambda *a: None)
    monkeypatch.setattr(cycle, "train_direct", lambda *a: None)
    monkeypatch.setattr(
        cycle, "_verify_candidate_checkpoint", lambda path, *a, **kw: {"checkpoint_id": path.name}
    )
    root = tmp_path / "run"
    metrics = {}
    for name, score in zip(("math", "coding", "chinese", "dialogue"), (0.78, 0.76, 0.58, 0.55)):
        metrics[name] = dict(
            type="external",
            protocol="test",
            reports=str(tmp_path),
            sha256="a" * 64,
            min_samples=100,
            floor=0.3,
            max_regression=0.05,
        )
        (tmp_path / name).mkdir()
        for uid, value in zip(("stage1", "stage2", "stage3"), (0.7, score, 0.72)):
            cycle.publish(
                tmp_path / name / (uid + ".json"),
                dict(
                    checkpoint_id=uid,
                    benchmark=name,
                    protocol="test",
                    dataset_sha256="a" * 64,
                    total=100,
                    score=value,
                ),
            )
    stages = [dict(mode="tokenizer")] + [
        dict(mode=m, steps=1, optional=m == "distill") for m in ("base", "distill", "dpo")
    ]

    def evaluate(*args):
        path = args[-1] / "report.json"
        cycle.publish(path, {"scoring": {"normalized": {"overall": {"accuracy": 0.8}}}})
        return path

    gates = [dict(suite="s", sha256="digest", min_accuracy=0.1, max_drop=0.1)]
    cycle.run_cycle(
        dict(stages=stages, evaluations=gates, run_dir=str(root), capabilities=metrics),
        lambda path: None,
        evaluate,
        GateRejected,
    )
    rejected = json.loads((root / "decision-2.json").read_bytes())
    assert not rejected["passed"]
    assert rejected["candidate"]["capability_failures"] == ["chinese", "dialogue"]
    assert Path(json.loads((root / "stage-3.json").read_bytes())["source"]["dir"]).name == "stage1"
    assert json.loads((root / "capabilities-3.json").read_bytes())["parent_id"] == "stage1"
    assert json.loads((root / "promoted.json").read_bytes())["mode"] == "dpo"
