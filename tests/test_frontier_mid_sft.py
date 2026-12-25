"""Single-device curriculum boundaries. The real process tests use isolated tiny checkpoints."""
import json
from itertools import takewhile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nanochat import local_recipe
from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.exposure import Exposure, supervision_report
from nanochat.training_routes.pipeline_audit import audit_stage_splits
from scripts import launch_text, mid_train, sft_cycle, training_cycle
from scripts.prepare_formal_data import mid_rows
from scripts.text_inventory import bind_view
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("count", [0, 1, 63, 64, 65, 127, 128, 129, 192, 256, 512])
def test_mid_rows_complete_groups(tmp_path, count):
    texts = [f"doc-{i}" for i in range(count)]
    for topic in ("film", "music", "travel"):
        root = tmp_path / topic
        root.mkdir()
        rows = [dict(messages=[dict(message=t)]) for t in texts]
        (root / "dev.json").write_text(json.dumps(rows))
    seen = set()
    data = list(takewhile(lambda r: r[0] in {"knowledge", "long"}, mid_rows(tmp_path, True, seen)))
    assert [text for kind, text in data if kind == "knowledge"] == texts
    groups = [text.split("\n\n") for kind, text in data if kind == "long"]
    assert len(groups) == count // 64 and all(len(group) == 64 for group in groups)
    assert [doc for group in groups for doc in group] == texts[:count // 64 * 64]
    assert seen == set(texts)


def test_mid_repetition_budget(tmp_path):
    spec = json.loads(Path("runs/mid_training.json").read_bytes())
    budgets = json.loads(Path("runs/mid_coverage.example.json").read_bytes())
    for row in budgets.values():
        row.update(max_train_repeat_ratio=.25)
    result = mid_train.apply_budget(spec, budgets)
    stages = mid_train.compile_plan(result, tmp_path)["stages"]
    assert len(stages) == 7
    for stage in stages:
        args = stage["args"]
        assert args[args.index("--max-train-repeat-ratio")+1] == "0.25"
        assert int(args[args.index("--accumulation-steps")+1]) == budgets[stage["name"]]["global_windows"]
    for bad in (True, -.1, 1.1, float("nan")):
        budgets["long"]["max_train_repeat_ratio"] = bad
        with pytest.raises(ValueError, match="repeat"):
            mid_train.apply_budget(spec, budgets)


def test_primary_floor_and_coverage():
    args = SimpleNamespace(min_supervised_tokens=8, min_train_tokens=6, steps=2, accumulation_steps=2,
                           min_train_coverage=1, max_train_repeat_ratio=1/3)
    e = Exposure(2, domain_supervision=True, primary=True)
    e.register(["train", "replay"])
    example = (([1, 2], [1, 2]),)
    e.record([example]*4, splits=["train", "replay", "train", "train"])
    windows = SimpleNamespace(documents={"train": [1, 2], "replay": [1]})
    report = supervision_report(e.counts, windows, None, args, 2)
    assert report["primary_tokens"] == 6 and report["supervised_tokens"] == 8
    assert report["successful_updates"] == 2 and report["repeat_ratio"] == 1/3
    assert report["global_windows"] == report["accumulation_steps"] == 2
    assert report["unique_documents"] == 2 and report["repeated_documents"] == 1
    for key, value, match in (("min_train_tokens", 7, "Primary"), ("min_supervised_tokens", 9, "below budget"),
                              ("max_train_repeat_ratio", .3, "repeat ratio")):
        bad = SimpleNamespace(**(vars(args) | {key: value}))
        supervision_report(e.counts, windows, None, bad, 1)
        with pytest.raises(ValueError, match=match):
            supervision_report(e.counts, windows, None, bad, 2)
    windows.documents["train"] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="document coverage"):
        supervision_report(e.counts, windows, None, args, 2)


@pytest.mark.parametrize("context", [2048, 4096, 8192, 12288])
def test_no_context_reversal(tmp_path, capsys, context):
    launch_text.main(["a800", "--plan", "--no-teacher", "--base-context", str(context),
                      "--stage-budgets", "runs/base_equal_context.example.json"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["stages"][1]["steps"] == 3
    summary = mid_train.budget_summary(dict(plan, stages=plan["stages"][:2]))
    assert [s["name"] for s in summary["stages"] if s["mode"] == "cpt"] == list(mid_train.ORDER)
    assert summary["stages"][1]["accumulation_steps"] * context == 245760
    compiled = mid_train.compile_plan(plan["mid_training"], tmp_path, source_context=context)
    args = next(s for s in compiled["stages"] if s["name"] == "long")["args"]
    assert args[args.index("--max-seq-len")+1] == "4096"
    assert ("--extend-context-to" in args) == (context < 4096)
    assert ("--require-full-length" in args) == (context >= 4096)


def test_12k_batch_rejected(capsys):
    with pytest.raises(SystemExit):
        launch_text.main(["a800", "--dry-run", "--no-teacher", "--base-context", "12288"])
    assert "total_batch_size (262144) must be a multiple" in capsys.readouterr().err


def _recipe(root, context=128):
    tokenizer = make_tokenizer()
    for split in ("train", "dev"):
        rows = [dict(task="qa", domain="zh", difficulty=i % 2, document_id=i, messages=[
            dict(role="user", content=f"{split}-question-{i}"), dict(role="assistant", content="answer" * 10)])
                for i in range(4)]
        (root / f"{split}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    weights = {"0": 1, "1": 1}
    spec = dict(seed=42, samples=4, field="difficulty", weights=weights,
                sources=[dict(id="qa", kind="jsonl", path=str(root))],
                repeat_limits={"difficulty": {"0": 0, "1": 0}, "domain": {"zh": 0}},
                coverage=dict(min_document_fraction=1, min_supervised_tokens=4,
                              supervised_shares={"0": .5, "1": .5}, max_share_error=0))
    plan, _, _ = local_recipe.build(spec, tokenizer, context+1)
    path = root / "frozen.json"
    path.write_text(json.dumps(plan))
    return tokenizer, plan, path


def test_recipe_difficulty(tmp_path):
    tokenizer, plan, _ = _recipe(tmp_path)
    selected, _ = local_recipe.replay(plan, tokenizer, 129)
    assert [r["difficulty"] for r in selected] == ["0", "1", "0", "1"]
    assert plan["coverage"]["supervised_tokens"] == sum(r["supervised"] for r in selected)
    assert plan["coverage"]["supervised_tokens"] < sum(r["inputs"] for r in selected)
    assert plan["coverage"]["document"]["used"] == 4
    plan["spec"]["coverage"]["min_supervised_tokens"] = 999
    with pytest.raises(ValueError, match="insufficient supervision"):
        local_recipe.build(plan["spec"], tokenizer, 129)


def test_nine_sft_tasks_and_tool_masks(tmp_path):
    answers = {
        "dialogue": "你好。", "instruction": "请打开文件。", "math": "三加五等于八。",
        "logic": "由传递性可得甲大于丙。", "code": "def add(x, y): return x+y",
        "tool": [dict(type="python", text="3+5"), dict(type="python_output", text="8"),
                 dict(type="text", text="结果是八。")],
        "structured": '{"answer": 8}', "verifiable": "8", "multiturn": "之前的答案是八。",
    }
    for split in ("train", "dev"):
        rows = []
        for task, answer in answers.items():
            messages = [dict(role="user", content=f"{split}-{task}"), dict(role="assistant", content=answer)]
            if task == "multiturn":
                messages[:0] = [dict(role="user", content=f"{split} 3+5?"), dict(role="assistant", content="8")]
            rows.append(dict(messages=messages, task=task))
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    spec = dict(seed=42, samples=9, field="task", weights=dict.fromkeys(answers, 1),
                sources=[dict(id="all", path=str(tmp_path), kind="jsonl")])
    tok = make_tokenizer()
    plan, selected, _ = local_recipe.build(spec, tok, 257)
    assert set(plan["distribution"]["task"]) == set(answers)
    assert all(0 < row["supervised"] < row["inputs"] for row in selected)
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(plan))
    stage = dict(mode="sft", args=[])
    sft_cycle.bind(stage, path)
    raw = sft_cycle.audit_rows(stage)
    audit_stage_splits([], sft_rows=raw)
    with pytest.raises(ValueError, match="leakage"):
        audit_stage_splits([], [dict(messages="train 3+5?")], sft_rows=raw)
    tool = next(row for row in selected if row["task"] == "tool")
    from nanochat.chat_protocol import render_supervised_conversation
    ids, mask, _ = render_supervised_conversation(tok, tool)
    start, end = (ids.index(tok.encode_special(f"<|output_{x}|>")) for x in ("start", "end"))
    assert not any(mask[start:end+1])


def test_formal_local_sft_plan(tmp_path, capsys):
    _, _, path = _recipe(tmp_path, 4096)
    args = ["a800", "--no-teacher", "--sft-local-recipe", str(path)]
    launch_text.main([*args, "--plan"])
    plan = json.loads(capsys.readouterr().out)
    bind_view(plan, tmp_path, {})
    stage = next(s for s in plan["stages"] if s["mode"] == "sft")
    assert stage["steps"] == -1 and not any(a.startswith("--sft-dataset-path") for a in stage["args"])
    assert training_cycle.validate(plan)
    with pytest.raises(ValueError, match="finite epoch"):
        training_cycle.validate(dict(plan, stages=[dict(s, steps=3) if s is stage else s for s in plan["stages"]]))
    unbound = dict(stage, steps=3)
    unbound.pop("local_recipe")
    with pytest.raises(ValueError, match="sft-local-recipe"):
        training_cycle.validate(dict(plan, stages=[unbound if s is stage else s for s in plan["stages"]]))
    launch_text.main([*args, "--dry-run"])
    report = json.loads(capsys.readouterr().out)
    row = next(s for s in report["stages"] if s["mode"] == "sft")
    assert row["epochs"] == 1 and row["samples"] == 4 and row["steps"] is None
    with pytest.raises(ValueError, match="leakage"):
        audit_stage_splits([], [dict(messages="train-question-1")], sft_rows=sft_cycle.audit_rows(stage))
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        training_cycle.validate(plan)


def test_one_epoch_sft_checkpoint(tmp_path):
    _, plan, path = _recipe(tmp_path)
    stage = dict(mode="sft", args=[])
    sft_cycle.bind(stage, path)
    targets = plan["coverage"]["supervised_tokens"]
    saved = dict(step=2, committed_examples=4, committed_targets=targets,
                 data_fingerprint=plan["recipe_sha256"],
                 config=dict(num_iterations=-1, sampling_recipe_sha256=plan["recipe_sha256"]))
    coverage = dict(committed_examples=4, effective_targets=targets, rejected_seen=0)
    meta = dict(sft_resume=saved, sft_coverage=coverage, sft_final_eval_required=True)
    assert sft_cycle.complete(stage, meta, 2)
    saved["committed_examples"] = coverage["committed_examples"] = 2
    saved["committed_targets"] = coverage["effective_targets"] = targets//2
    assert not sft_cycle.complete(stage, meta, 2)
    saved["committed_examples"] = coverage["committed_examples"] = 4
    with pytest.raises(ValueError, match="effective targets"):
        sft_cycle.complete(stage, meta, 2)
    saved["config"]["sampling_recipe_sha256"] = "changed"
    with pytest.raises(ValueError, match="identity"):
        sft_cycle.complete(stage, meta, 2)


def _real_epoch(tmp_path, monkeypatch, device, *, interrupt=False):
    tokenizer, plan, path = _recipe(tmp_path)
    cfg = small_config(tokenizer)
    cfg.sequence_len = 128
    cfg.compute_dtype = "float32"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = GPT(cfg)
        model.init_weights()
    base = tmp_path / "base_checkpoints" / "mixed"
    save_checkpoint(base, 0, model.state_dict(), None,
                    {**bind_model_config(cfg), "base_lr_scale": .015625, "training_schedule": {"total_batch_size": 128}},
                    tokenizer=tokenizer)
    parent = dict(family="base", step=0, checkpoint_id=json.loads((base/"meta_000000.json").read_bytes())["checkpoint_id"])
    stage = dict(mode="sft", args=[
        f"--device-type={device}", "--compute-dtype=float32", "--attention-backend=sdpa", "--cuda-graph=off",
        "--device-batch-size=1", "--total-batch-size=128", "--eval-every=-1", "--eval-tokens=512",
        "--chatcore-every=-1", "--save-every=1", "--min-val-examples=1", "--min-val-targets=1",
        "--min-val-task-examples=1", "--isolate-conversations=1", "--reset-conversation-positions=1",
    ])
    sft_cycle.bind(stage, path)
    output = tmp_path / "chatsft_checkpoints" / "mixed"
    for k, v in dict(NANOCHAT_OFFLINE="1", WANDB_MODE="disabled", OMP_NUM_THREADS="1",
                     MKL_NUM_THREADS="1", TORCH_COMPILE_DISABLE="1").items():
        monkeypatch.setenv(k, v)
    with training_cycle.base_directory(tmp_path):
        if interrupt:
            from test_sft_trajectory import _run
            def stop_at_first_save(module, args):
                assert module == "chat_sft"
                proc = _run(args, tmp_path, crash=True)
                assert proc.returncode == 75, proc.stdout + proc.stderr
                raise InterruptedError("after first committed update")
            with monkeypatch.context() as patch:
                patch.setattr(training_cycle, "execute", stop_at_first_save)
                with pytest.raises(InterruptedError, match="after first committed"):
                    training_cycle.train_direct(stage, output, parent)
            assert (output / "meta_000001.json").exists()
        step = training_cycle.train_direct(stage, output, parent)
        assert step == 4 and training_cycle.sft_evaluation_complete(output, step)
        monkeypatch.setattr(training_cycle, "execute", lambda *a: pytest.fail("completed SFT ran twice"))
        assert training_cycle.train_direct(stage, output, parent) == step
    weights, optim, meta, _ = load_checkpoint_with_tokenizer(output, step, torch.device("cpu"), load_optimizer=True)
    assert optim and any(not torch.equal(weights[k], p) for k, p in model.named_parameters())
    assert meta["sft_coverage"]["effective_targets"] == plan["coverage"]["supervised_tokens"]
    assert meta["sft_exposures"]["local_distribution"]["difficulty"]["0"]["samples"] == 2


def test_local_sft_cycle_cpu(tmp_path, monkeypatch):
    _real_epoch(tmp_path, monkeypatch, "cpu")


def test_local_sft_resume_cpu(tmp_path, monkeypatch):
    _real_epoch(tmp_path, monkeypatch, "cpu", interrupt=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="single CUDA device required")
def test_local_sft_cycle_cuda(tmp_path, monkeypatch):
    _real_epoch(tmp_path, monkeypatch, "cuda")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="single CUDA device required"))])
def test_mid_real_update_and_repetition_gate(tmp_path, monkeypatch, device):
    import sys
    from scripts import stage_train
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len = 128
    cfg.compute_dtype = "float32"
    model = GPT(cfg)
    model.init_weights()
    source = tmp_path / "parent"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    args = ["cpt", f"--device={device}", "--compute-dtype=float32", "--attention-backend=sdpa",
            "--cuda-graph=off", "--steps=1", f"--source-dir={source}", "--source-step=0",
            "--max-seq-len=64", "--require-full-length", "--sampler=fair", "--accumulation-steps=2",
            "--min-supervised-tokens=1", "--min-train-tokens=1", "--min-train-coverage=1"]
    for split, word in [("train", "x"), ("validation", "y")]:
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps(dict(text=word*128, order_id=split)))
        args.append(f"--{split}={path}")
    output = tmp_path / "accepted"
    monkeypatch.setattr(sys, "argv", [*args, f"--output-dir={output}", "--max-train-repeat-ratio=.5"])
    stage_train.main("cpt")
    weights, optim, meta, _ = load_checkpoint_with_tokenizer(output, 1, torch.device("cpu"), load_optimizer=True)
    assert optim and any(not torch.equal(weights[k], p) for k, p in model.named_parameters())
    report = meta["stage_training"]["budget"]
    assert report["successful_updates"] == 1 and report["global_windows"] == 2
    assert report["repeat_ratio"] == .5 and report["primary_tokens"] == report["supervised_tokens"] > 0
    assert meta["model_config"]["sequence_len"] == 128 and meta["stage_training"]["exposure"]["length"] == 64
    rejected = tmp_path / "rejected"
    monkeypatch.setattr(sys, "argv", [*args, f"--output-dir={rejected}", "--max-train-repeat-ratio=.49"])
    with pytest.raises(ValueError, match="document repeat ratio exceeds budget"):
        stage_train.main("cpt")
    assert not list(rejected.glob("meta_*.json"))
