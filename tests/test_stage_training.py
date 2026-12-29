"""Exercise each stage through its entry point and a real verified checkpoint."""

import json
import os
import runpy
import subprocess
import sys

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts.stage_train import encode_row, sampling_schedule
from test_checkpoint_manager import make_tokenizer, small_config


def chat_row(prompt, answer):
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


@pytest.mark.parametrize("dsa", [False, True])
@pytest.mark.parametrize("entry,train,validation,logits_kd", [
    ("cpt_train", {"text": "中国"}, {"text": "中文"}, False),
    ("distill_train", chat_row("一", "二"), chat_row("三", "四"), False),
    ("distill_train", chat_row("一", "二"), chat_row("三", "四"), True),
    ("chat_dpo", {"prompt": "一", "chosen": "二", "rejected": "三"},
     {"prompt": "四", "chosen": "五", "rejected": "六"}, False),
])
def test_stage_publishes_loadable_checkpoint(tmp_path, monkeypatch, entry, train, validation, logits_kd, dsa):
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.sequence_len = 32
    if dsa:
        config.dsa_top_k = 128
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()

    source = tmp_path / "source"
    output = tmp_path / "output"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    argv = [entry, "--source-dir", str(source), "--source-step", "0", "--output-dir", str(output),
            "--steps", "1", "--device", os.getenv("NANOCHAT_STAGE_TEST_DEVICE", "cpu")]
    for name, row in (("train", train), ("validation", validation)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        argv.extend((f"--{name}", str(path)))
    if logits_kd:
        argv.extend(("--teacher-dir", str(source), "--teacher-step", "0"))
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_module(f"scripts.{entry}", run_name="__main__")

    restored, _, metadata = build_model(output, 1, torch.device("cpu"), "eval")
    if dsa:
        assert restored.transformer.h[0].attn.dsa_backward == "visible"
    assert any(not torch.equal(restored.state_dict()[name], value) for name, value in model.state_dict().items())
    training = metadata["stage_training"]
    assert training["source"]["step"] == 0
    assert len(training["inputs"]["train"]["sha256"]) == 64
    assert training["after"]["validation"]["loss"] >= 0
    if entry == "chat_dpo":
        assert training["before"]["validation"]["preference_accuracy"] == 0.5


@pytest.mark.parametrize("entry, train, validation", [
    ("cpt_train", {"text": "中国"}, {"text": "中文"}),
    ("distill_train", chat_row("一", "二"), chat_row("三", "四")),
])
def test_default_stage_rejects_shared_source_document(tmp_path, monkeypatch, entry, train, validation):
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.sequence_len = 32
    model = GPT(config)
    model.init_weights()
    source = tmp_path / "source"
    output = tmp_path / "output"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    argv = [entry, "--source-dir", str(source), "--source-step", "0", "--output-dir", str(output),
            "--steps", "1", "--device", "cpu"]
    for name, row in (("train", dict(train, source_document_id="book")),
                      ("validation", dict(validation, document_id="book"))):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        argv.extend((f"--{name}", str(path)))
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match=r"Validation leakage: .*\(document\)"):
        runpy.run_module(f"scripts.{entry}", run_name="__main__")


def test_dpo_masks_assistant_history():
    tokenizer = make_tokenizer()
    prompt = chat_row("一", "二")["messages"] + [{"role": "user", "content": "三"}]
    pair, = encode_row({"prompt": prompt, "chosen": "四", "rejected": "五"}, "dpo", tokenizer, 64)
    for (_, targets), reply in zip(pair, ("四", "五")):
        assert [token for token in targets if token != -100] == (
            tokenizer.encode(reply) + [tokenizer.encode_special("<|assistant_end|>")]
        )


def test_curriculum_changes_weights_at_configured_step(tmp_path):
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps([
        {"start_step": 1, "weights": {"train": 1}},
        {"start_step": 4, "weights": {"hard": 1}},
    ]), encoding="utf-8")
    phases, _ = sampling_schedule(path, {"train", "hard"}, 4)
    assert phases == {1: (("train",), (1,)), 4: (("hard",), (1,))}
    with pytest.raises(ValueError):
        sampling_schedule(path, {"train", "hard"}, 3)


def test_token_weighted_fair_sampling_balances_supervision_across_ranks():
    from nanochat.training_routes.fairness import FairSampler
    from nanochat.training_routes.sampling import supervised_tokens_per_example

    datasets = {
        "short": [(([1, 2], [-100, 2]),)] * 100,
        "long": [(([1] * 5, [-100] + [2] * 4),)] * 100,
    }
    means = supervised_tokens_per_example(datasets)
    assert means == {"short": 1, "long": 4}
    weights = [1 / means[name] for name in datasets]
    samplers = [FairSampler(42), FairSampler(42)]
    total = dict.fromkeys(datasets, 0)
    seen = {name: set() for name in datasets}
    for _ in range(25):
        sources = [sampler.choose(datasets, weights) for sampler in samplers]
        assert sources[0] == sources[1]
        for rank, (sampler, source) in enumerate(zip(samplers, sources)):
            index = sampler.index(source, len(datasets[source]), rank, 2)
            assert index not in seen[source]
            seen[source].add(index)
            total[source] += means[source]
    assert total == {"short": 40, "long": 40}


@pytest.mark.parametrize("storage,sampler,budget,token_weighted", [
    ("memory", "uniform", False, False), ("disk", "uniform", False, False),
    ("disk", "fair", False, False), ("memory", "uniform", True, False),
    ("disk", "fair", True, False), ("disk", "fair", False, True),
])
def test_interrupted_cpt_resumes_with_identical_weights(tmp_path, monkeypatch, storage, sampler, budget, token_weighted):
    from scripts import stage_train
    from nanochat.checkpoint_manager import find_last_step

    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    source = tmp_path / "source"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('{"text":"abc"}\n{"text":"defgh"}\n', encoding="utf-8")
    val.write_text('{"text":"ijk"}\n', encoding="utf-8")
    argv = ["cpt", "--source-dir", str(source), "--source-step", "0",
            "--train", str(train), "--validation", str(val), "--steps", "3",
            "--accumulation-steps", "2", "--device", "cpu", "--example-storage", storage, "--sampler", sampler]
    if token_weighted:
        replay = tmp_path / "replay.jsonl"
        replay.write_text('{"text":"q"}\n', encoding="utf-8")
        argv.extend(["--token-weighted-sampling", "--replay", str(replay), "--replay-fraction", ".5"])
    uninterrupted = tmp_path / "uninterrupted"
    if budget:
        rejected = tmp_path / "rejected"
        monkeypatch.setattr(sys, "argv", argv + ["--output-dir", str(rejected), "--min-supervised-tokens", "100"])
        with pytest.raises(ValueError, match="below budget"):
            stage_train.main("cpt")
        assert not list(rejected.glob("meta_000003.json"))
        argv.extend(["--min-supervised-tokens", "6", "--audit-domain-supervision"])
        if sampler == "fair":
            argv.extend(["--min-train-tokens=6", "--min-train-coverage=1"])
    resumed = tmp_path / "resumed"
    monkeypatch.setattr(sys, "argv", argv + ["--output-dir", str(uninterrupted)])
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "0")
    stage_train.main("cpt")
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "3")
    if token_weighted:
        args_cache = tmp_path / "cpt_tokens"
        argv.extend(["--tokenized-cache-dir", str(args_cache)])

    class PendingStop:
        polls = iter([False, True])

        @property
        def requested(self):
            return next(self.polls)

        def install(self):
            pass

        def restore(self):
            pass

    monkeypatch.setattr(sys, "argv", argv + ["--output-dir", str(resumed)])
    with monkeypatch.context() as stop_patch:
        if storage == "disk":
            from scripts.optimization_profile import BudgetGuard
            decisions = iter([True, True, False])

            def can_start_step(*_):
                allowed = next(decisions)
                if not allowed:
                    assert find_last_step(resumed, purpose="resume") == 1
                return allowed

            stop_patch.setattr(BudgetGuard, "can_start_step", can_start_step)
            stop_patch.setattr(stage_train, "checkpoint_timer_due_on_primary",
                               lambda elapsed, interval, **kwargs: interval == 5)
            stop_patch.setattr(sys, "argv", sys.argv + [
                "--gpu-budget-hours", "1", "--save-every-seconds", "5",
            ])
        else:
            class StopBeforeUpdate(PendingStop):
                requested = True

            stop_patch.setattr(stage_train, "StopSignals", StopBeforeUpdate)
            with pytest.raises(SystemExit) as early:
                stage_train.main("cpt")
            assert early.value.code == 130
            assert not list(resumed.glob("meta_*.json"))
            stop_patch.setattr(stage_train, "StopSignals", PendingStop)
        with pytest.raises(SystemExit) as interrupted:
            stage_train.main("cpt")
    assert interrupted.value.code == 130
    assert find_last_step(resumed, purpose="resume") == 1
    monkeypatch.setattr(sys, "argv", argv + ["--output-dir", str(resumed), "--resume-step", "1"])
    original = train.read_bytes()
    train.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="Resume contract"):
        stage_train.main("cpt")
    train.write_bytes(original)
    stage_train.main("cpt")

    expected, _, reference = build_model(uninterrupted, 3, torch.device("cpu"), "eval")
    actual, _, restored = build_model(resumed, 3, torch.device("cpu"), "eval")
    if token_weighted:
        assert len(list(args_cache.glob("*.sqlite3"))) >= 1
        assert restored["stage_training"]["settings"]["supervised_tokens_per_example"] == {
            "train": (len(tokenizer.encode("abc")) + len(tokenizer.encode("defgh"))) / 2,
            "replay": float(len(tokenizer.encode("q"))),
        }
    if budget:
        counts = restored["stage_training"]["budget"]
        assert counts == reference["stage_training"]["budget"]
        assert counts["successful_updates"] == 3
        assert counts["supervised_tokens"] == restored["stage_training"]["exposure"]["corpus/train/supervised_tokens"]
        assert counts["supervised_tokens"] >= counts["planned_tokens"] == 6
        if sampler == "fair":
            assert counts["unique_documents"] == 2 and counts["repeated_documents"] == 4
            assert counts["dataset_coverage"] == 1 and counts["optimizer_update_tokens"] == 24
            assert counts["sources"]["train"]["window_epochs"] == 3
    assert all(torch.equal(actual.state_dict()[key], value) for key, value in expected.state_dict().items())


@pytest.mark.parametrize("fault", ["signal", "nonfinite"])
def test_stage_rank_local_fault_is_shared(tmp_path, fault):
    tokenizer = make_tokenizer()
    model = GPT(small_config(tokenizer))
    model.init_weights()
    source, output = tmp_path / "source", tmp_path / "output"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tokenizer)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('{"text":"abc"}\n{"text":"def"}\n', encoding="utf-8")
    val.write_text('{"text":"ijk"}\n', encoding="utf-8")
    worker = tmp_path / "worker.py"
    worker.write_text("""
import os
import signal
import torch
from scripts import stage_train

make_objective = stage_train.make_objective

def inject(mode, model, *args):
    objective = make_objective(mode, model, *args)

    def call(*args):
        loss, stats = objective(*args)
        if torch.is_grad_enabled() and os.environ["RANK"] == "1":
            if os.environ["STAGE_TEST_FAULT"] == "signal":
                os.kill(os.getpid(), signal.SIGTERM)
            else:
                loss = loss * float("nan")
        return loss, stats

    return call

stage_train.make_objective = inject
stage_train.main("cpt")
""", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         str(worker), "--source-dir", str(source), "--source-step", "0", "--output-dir", str(output),
         "--train", str(train), "--validation", str(val), "--steps", "2", "--device", "cpu",
         "--parallel", "data"],
        env={**os.environ, "STAGE_TEST_FAULT": fault, "PYTHONPATH": os.pathsep.join(
            filter(None, [os.getcwd(), os.environ.get("PYTHONPATH")])
        )},
        capture_output=True, text=True, timeout=120,
    )
    log = result.stdout + result.stderr
    assert result.returncode != 0, log
    if fault == "signal":
        from nanochat.checkpoint_manager import find_last_step
        assert log.count('{"interrupted_at": 1}') == 2, log
        assert find_last_step(output, purpose="resume") == 1
    else:
        assert log.count("ValueError: Nonfinite training loss on update 1") == 2, log
        assert not list(output.glob("meta_*.json"))


def test_pipeline_halts_on_failed_gate_and_reuses_accepted_checkpoint(tmp_path, monkeypatch):
    from scripts.stage_pipeline import run_pipeline

    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    source = tmp_path / "source"
    output = tmp_path / "out"
    blocked = tmp_path / "blocked"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('{"text":"abc"}\n', encoding="utf-8")
    val.write_text('{"text":"def"}\n', encoding="utf-8")
    args = ["--train", str(train), "--validation", str(val), "--device", "cpu"]
    manifest = tmp_path / "pipeline.json"
    definition = {
        "version": 1, "source": {"dir": str(source), "step": 0}, "stages": [
            {"name": "first", "mode": "cpt", "output_dir": str(output), "steps": 1, "args": args,
             "gates": [{"split": "validation", "metric": "loss", "op": "max", "value": -1}]},
            {"name": "second", "mode": "cpt", "output_dir": str(blocked), "steps": 1, "args": args},
        ],
    }
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    manifest.write_text(json.dumps(definition), encoding="utf-8")
    with pytest.raises(ValueError, match="failed gate"):
        run_pipeline(manifest)
    assert not blocked.exists()
    checkpoint = (output / "meta_000001.json").read_bytes()
    definition["stages"][0]["gates"][0]["value"] = 100
    manifest.write_text(json.dumps(definition), encoding="utf-8")
    run_pipeline(manifest)
    assert (output / "meta_000001.json").read_bytes() == checkpoint
    second = json.loads((blocked / "meta_000001.json").read_bytes())
    assert second["stage_training"]["source"]["checkpoint_id"] == json.loads(checkpoint)["checkpoint_id"]
    train.write_bytes(train.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="input train changed"):
        run_pipeline(manifest)
