"""Run from WSL with the selected repository and its tests on PYTHONPATH."""
from copy import deepcopy
import sys
import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts import stage_train
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("kind", ["adamw", "cpu-adamw"])
def test_stage_resume_and_fault(tmp_path, monkeypatch, kind):
    tok = make_tokenizer()
    torch.manual_seed(42)
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    model = GPT(cfg)
    model.init_weights()
    source = tmp_path / "source"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('{"text":"abc"}\n{"text":"defgh"}\n', encoding="utf-8")
    val.write_text('{"text":"ijk"}\n', encoding="utf-8")
    argv = ["cpt", "--source-dir", str(source), "--source-step", "0",
            "--train", str(train), "--validation", str(val), "--steps", "4",
            "--accumulation-steps", "2", "--device", "cpu", "--optimizer", kind,
            "--save-every", "2"]
    make_optimizer = stage_train.make_optimizer
    traces = {"full": [], "split": [], "fault": []}

    def run(name, *, stop=False, resume=False):
        with monkeypatch.context() as patch:
            torch.manual_seed(101)
            patch.setattr(sys, "argv", argv + ["--output-dir", str(tmp_path / name)]
                          + (["--resume-step", "2"] if resume else []))
            signals = stage_train.StopSignals()
            patch.setattr(stage_train, "StopSignals", lambda: signals)
            patch.setattr(signals, "install", lambda: None)
            patch.setattr(signals, "restore", lambda: None)

            def observe(net, args):
                opt = make_optimizer(net, args)
                native = getattr(opt, "optimizer", opt)
                def after(*_):
                    traces[name].append(deepcopy((
                        [p.grad for p in net.parameters()],
                        native.state_dict(),
                        [p.detach() for p in native.param_groups[0]["params"]],
                        torch.get_rng_state(),
                    )))
                    if stop and len(traces[name]) == 2:
                        signals.requested = True
                native.register_step_post_hook(after)
                return opt
            patch.setattr(stage_train, "make_optimizer", observe)
            if name == "fault" and stop:
                def poison(directory, step, weights, state, *args, **kwargs):
                    row = next(iter(state["state"].values()))
                    row["exp_avg"] = torch.full_like(row["exp_avg"], 1e39, dtype=torch.float64)
                    # Simulate an old writer without the new publication check.
                    with monkeypatch.context() as legacy:
                        legacy.setattr("nanochat.training_ops.health.require_finite_state", lambda *args: None)
                        save_checkpoint(directory, step, weights, state, *args, **kwargs)
                patch.setattr(stage_train, "save_checkpoint", poison)
            if stop:
                with pytest.raises(SystemExit) as error:
                    stage_train.main("cpt")
                assert error.value.code == 130
            else:
                stage_train.main("cpt")

    run("full")
    run("split", stop=True)
    run("split", resume=True)
    assert len(traces["split"]) == len(traces["full"]) == 4
    torch.testing.assert_close(traces["full"], traces["split"], rtol=0, atol=0)
    for step in (2, 4):
        def checkpoint(name):
            model, state, meta = load_checkpoint(tmp_path / name, step, torch.device("cpu"), load_optimizer=True)
            return model, state, meta["stage_training"]["after"]
        torch.testing.assert_close(checkpoint("split"), checkpoint("full"), rtol=0, atol=0)
    print("EXACT_CPT", kind)
    run("fault", stop=True)
    with pytest.raises(ValueError, match="exp_avg"):
        run("fault", resume=True)
    assert len(traces["fault"]) == 2
    assert not (tmp_path / "fault" / "meta_000004.json").exists()
