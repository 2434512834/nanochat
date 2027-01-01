"""Regression coverage for the text curriculum at stage boundaries."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from eval.stage_metrics import evaluate_stage
from nanochat import checkpoint_manager
from nanochat.gpt import GPT
from nanochat.inference import load_inference_model
from nanochat.model_config import bind_model_config
from nanochat.training_config import accumulation_plan
from nanochat.training_routes.pipeline_audit import audit_stage_splits
from scripts import stage_train, training_cycle
from scripts.post_train import read_rows
from scripts.training_cli import sft_parser
from test_checkpoint_manager import make_tokenizer, small_config
from test_campaign import sft_quality_fixture


def test_cycle_sft_fresh_resume_and_pending_report(tmp_path, monkeypatch):
    out = tmp_path / "stage1"
    out.mkdir()
    stage = dict(mode="sft", steps=3)
    parent = dict(family="cpt", step=7)
    calls = []
    monkeypatch.setattr(training_cycle, "execute",
                        lambda module, args: calls.append(sft_parser().parse_args(args)))
    metadata, report = sft_quality_fixture(3, "A")
    monkeypatch.setattr(training_cycle, "_verify_candidate_checkpoint",
                        lambda *a, **kw: dict(metadata, checkpoint_id="A"))
    with pytest.raises(ValueError, match="needs final evaluation"):
        training_cycle.train_direct(stage, out, parent)
    assert (calls[-1].init_source, calls[-1].model_step, calls[-1].resume_step) == ("cpt", 7, None)
    run_id = "1" * 32
    monkeypatch.setattr(training_cycle, "_read_metadata",
                        lambda directory, step: dict(run_identity=dict(run_id=run_id)))
    monkeypatch.setattr(training_cycle, "find_last_step", lambda *a, **kw: step)
    for step in (1, 2, 3):
        (out / f"meta_{step:06d}.json").touch()
        with pytest.raises(ValueError, match="needs final evaluation"):
            training_cycle.train_direct(stage, out, parent)
        if step < 3:
            assert calls[-1].resume and calls[-1].run_id == run_id
        assert calls[-1].model_tag == "stage1"
        assert (calls[-1].resume_step, calls[-1].model_step) == (step, None)
    path = out / "sft_eval_000003.json"
    training_cycle.publish(path, dict(report, checkpoint_id="B"))
    with pytest.raises(ValueError, match="different checkpoint"):
        training_cycle.train_direct(stage, out, parent)
    training_cycle.publish(path, report)
    training_cycle.publish(out / "labels.json", {"final": {"step": 3, "checkpoint_id": "A"}})
    monkeypatch.setattr(training_cycle, "resolve_checkpoint", lambda *a, **kw: SimpleNamespace(step=3))
    assert training_cycle.train_direct(stage, out, parent) == 3
    assert len(calls) == 4


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_validation_restores_mode(training, fail):
    model = torch.nn.Sequential(torch.nn.Dropout(.5)).train(training)

    def objective(example):
        assert not torch.is_grad_enabled()
        assert not model.training and not model[0].training
        if fail:
            raise ValueError("validation error")
        return torch.tensor(2.), None

    def run():
        return evaluate_stage([1], model=model, mode="cpt", validation_objective=objective,
                              example_weight=lambda _: 1, tokenizer=None, limit=1, args=None,
                              rollout=None, tasks=None)

    if fail:
        with pytest.raises(ValueError, match="validation error"):
            run()
    else:
        assert run() == {"loss": 2.}
    assert model.training is training and model[0].training is training


def test_example_sft_batch_matches_long_context():
    stages = json.loads(Path("configs/training/training_cycle.example.json").read_bytes())["stages"]
    context = [s for s in stages if s["mode"] == "context"][-1]
    capacity, = [int(a.split("=")[1]) for a in context["args"] if a.startswith("--extend-context-to=")]
    args = sft_parser().parse_args(next(s["args"] for s in stages if s["mode"] == "sft"))
    assert args.max_seq_len == capacity == 131072
    for world_size in (1, 2, 4):
        _, micro, steps = accumulation_plan(args.total_batch_size, args.device_batch_size,
                                            args.max_seq_len, world_size)
        assert steps == 4 // world_size and args.eval_tokens >= micro


@pytest.mark.parametrize("tail", ['"chosen":"wrong","chosen":"right"',
                                  '"chosen":"a","meta":{"x":1,"x":2}',
                                  '"chosen":"a","weight":NaN', '"chosen":"a","weight":1e999'])
def test_stage_and_audit_reject_ambiguous_json(tmp_path, tail):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('\n{"prompt":"x","rejected":"no",' + tail + '}\n')
    val.write_text('{"prompt":"y","chosen":"yes","rejected":"no"}\n')
    args = ["--train", str(train), "--validation", str(val)]
    with pytest.raises(ValueError, match="train.jsonl:2:"):
        audit_stage_splits([dict(name="preference", mode="dpo", args=args)])
    with pytest.raises(ValueError, match="train.jsonl:2:"):
        stage_train.load_examples(train, lambda row: pytest.fail("Invalid data reached encoding"))
    with pytest.raises(ValueError, match="Duplicate JSON key|must be finite"):
        read_rows(train, {})


def test_inference_loads_rl_and_rlvr_from_separate_families(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint_manager, "get_base_dir", lambda: str(tmp_path))
    tokenizer = make_tokenizer()
    cfg = small_config(tokenizer)
    cfg.compute_dtype = "float32"
    ids = []
    for source, directory in (("rl", "chatrl_checkpoints"), ("rlvr", "rlvr_checkpoints")):
        model = GPT(cfg)
        model.init_weights()
        path = tmp_path / directory / "stage6"
        checkpoint_manager.save_checkpoint(path, 100, model.state_dict(), None,
                                           bind_model_config(cfg), tokenizer=tokenizer)
        loaded, _, meta = load_inference_model(source, torch.device("cpu"), model_tag="stage6",
                                               step=100, attention_backend="sdpa", diagnostic_checkpoint=True)
        uid = json.loads((path / "meta_000100.json").read_bytes())["checkpoint_id"]
        assert meta["checkpoint_id"] == uid
        assert torch.equal(loaded.transformer.wte.weight, model.transformer.wte.weight)
        ids.append(uid)
    assert ids[0] != ids[1]
