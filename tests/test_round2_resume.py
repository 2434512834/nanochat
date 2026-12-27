"""Real FP16 model compilation with a signal between updates two and three."""
import json

import pytest
import torch

import test_base_four_step_resume as trajectory
import test_base_signal_resume as base


_COMPILE = r"""
import nanochat.gpt_compile as gpt_compile

original_compile = torch.compile
original_compile_gpt = gpt_compile.compile_gpt

def compile_and_watch(model, **kwargs):
    def inductor(graph, inputs):
        compiled_graph = torch._inductor.compile(graph, inputs)
        print("COMPILED_GPT_TRAJECTORY", flush=True)
        return compiled_graph

    compiled = original_compile_gpt(model, backend=inductor, **kwargs)

    def observe(module, args, kw):
        if torch.is_grad_enabled() and len(args) >= 2:
            assert "reset_document_positions" not in kw
            consumed.append([args[0].tolist(), args[1].tolist(), kw["document_ids"].tolist()])

    compiled.register_forward_pre_hook(observe, with_kwargs=True)
    return compiled

gpt_compile.compile_gpt = compile_and_watch
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FP16 training")
def test_compiled_fp16_signal_resume_exact(tmp_path, monkeypatch):
    monkeypatch.delenv("NANOCHAT_STRICT_REPLAY", raising=False)
    hook = trajectory._OBSERVE.replace("GPT.forward = trace_inputs", _COMPILE)
    full, part, args = trajectory._prepare(tmp_path, monkeypatch, hook)
    monkeypatch.setattr(base, "_RUN_BASE", base._RUN_BASE.replace(
        "torch.compile = no_compile", "assert torch.compile is original_compile"))
    args[args.index("--device-type=cpu")] = "--device-type=cuda"
    args.extend(["--compute-dtype=float16", "--cuda-graph=off", "--max-fp16-retries=6"])

    def run(root, *extra):
        result = base._run_training([*args, *extra], base_dir=root, send_signal=False, offline=True)
        assert result.returncode == 0, result.stdout[-1200:] + result.stderr[-1800:]
        assert "COMPILED_GPT_TRAJECTORY" in result.stdout

    run(full)
    with monkeypatch.context() as env:
        env.setenv("EXIT_AT_TWO", "1")
        run(part)
    directory = part / "base_checkpoints" / "trajectory"
    assert trajectory.checkpoints.find_last_step(directory, purpose="resume") == 2
    meta = json.loads((directory / "meta_000002.json").read_bytes())
    assert meta["optimization_run"]["status"] == "signal_stopped"
    run(part, "--resume-from-step=2")

    for step in range(1, 5):
        roots = (full, part)
        observed = [json.loads((r / f"observed-{step}.json").read_bytes()) for r in roots]
        assert len(observed[0]["consumed"]) >= 2 and observed[0]["valid_targets"] > 0
        trajectory._exact(*observed)
        gradients = [torch.load(r / f"observed-{step}.pt", map_location="cpu", weights_only=True)
                     for r in roots]
        assert any(g is not None and g.count_nonzero() for group in gradients[0] for g in group)
        trajectory._exact(*gradients)
        left, right = [trajectory.checkpoints.load_checkpoint_with_tokenizer(
            r / "base_checkpoints" / "trajectory", step, torch.device("cpu"), load_optimizer=True)
            for r in roots]
        trajectory._exact(left[:2], right[:2])
        for key in ("training_schedule", "amp_scaler", "dataloader", "precision_policy",
                    "model_config", "val_bpb", "optimizer_group_initial_lrs"):
            trajectory._exact(left[2][key], right[2][key])
        for key in ("smooth_train_loss", "total_overflows", "torch_rng_states",
                    "cumulative_data_metrics", "source_supervised_tokens", "domain_supervised_tokens"):
            trajectory._exact(left[2]["loop_state"][key], right[2]["loop_state"][key])
